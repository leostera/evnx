defmodule EvNX.Tasks.PongCLI do
  @moduledoc """
  Evolvable task facade for controlling the installed `pong-cli` TUI.
  """

  alias EvNX.{Evaluator, Genome, Random}
  alias EvNX.Tasks.PongCLI.Adapter

  @type action :: :up | :down | :stay

  @spec seed_genome(keyword()) :: Genome.t()
  def seed_genome(opts \\ []) do
    rng = Random.seed(Keyword.get(opts, :seed, 1))
    {genome, _rng} = seed_genome(rng, opts)
    genome
  end

  @spec seed_genome(Random.state(), keyword()) :: {Genome.t(), Random.state()}
  def seed_genome(rng, opts) do
    Genome.fully_connected(8, 1, rng,
      output_activation: Keyword.get(opts, :output_activation, :tanh),
      weight_range: Keyword.get(opts, :weight_range, {-1.0, 1.0})
    )
  end

  @spec evaluate(Genome.t(), keyword()) :: map()
  def evaluate(%Genome{} = genome, opts \\ []) do
    episodes = Keyword.get(opts, :episodes, 1)

    if episodes > 1 do
      genome
      |> evaluate_many(episodes, Keyword.put(opts, :episodes, 1))
      |> aggregate_results()
    else
      evaluate_once(genome, opts)
    end
  end

  defp evaluate_once(%Genome{} = genome, opts) do
    adapter_mod = Keyword.get(opts, :adapter, Adapter)

    case adapter_mod.start(opts) do
      {:ok, adapter} ->
        try do
          run_episode(genome, adapter_mod, adapter, opts)
        after
          adapter_mod.close(adapter)
        end

      {:error, reason} ->
        %{fitness: -1_000.0, error: reason, frames: 0, hits: 0, misses: 1, score: 0}
    end
  end

  @spec play(Genome.t(), keyword()) :: map()
  def play(%Genome{} = genome, opts \\ []) do
    opts
    |> Keyword.put_new(:mirror?, true)
    |> Keyword.put_new(:stop_on_miss?, false)
    |> Keyword.put(:episodes, 1)
    |> then(&evaluate(genome, &1))
  end

  @spec action_from_output(number(), number()) :: action()
  def action_from_output(value, deadzone \\ 0.2)
  def action_from_output(value, deadzone) when value < -deadzone, do: :up
  def action_from_output(value, deadzone) when value > deadzone, do: :down
  def action_from_output(_value, _deadzone), do: :stay

  defp run_episode(genome, adapter_mod, adapter, opts) do
    max_frames = Keyword.get(opts, :frames, 600)

    case adapter_mod.observe(adapter, opts) do
      {:ok, observation, adapter} ->
        metrics = %{
          fitness: 0.0,
          frames: 0,
          hits: 0,
          misses: 0,
          score: 0,
          left_score: observation.scores.left,
          right_score: observation.scores.right
        }

        loop(genome, adapter_mod, adapter, observation, metrics, max_frames, opts)

      {:error, reason, _adapter} ->
        %{fitness: -500.0, error: reason, frames: 0, hits: 0, misses: 1, score: 0}
    end
  end

  defp loop(_genome, _adapter_mod, _adapter, _observation, metrics, 0, opts),
    do: finalize(metrics, opts)

  defp loop(genome, adapter_mod, adapter, observation, metrics, frames_left, opts) do
    output =
      genome
      |> Evaluator.forward(observation.inputs)
      |> Nx.to_flat_list()
      |> hd()

    action = action_from_output(output, Keyword.get(opts, :deadzone, 0.2))

    case adapter_mod.step(adapter, action, opts) do
      {:ok, next_observation, adapter} ->
        missed? = next_observation.scores.right > metrics.right_score
        metrics = update_metrics(metrics, observation, next_observation, opts)

        if halt_episode?(metrics, missed?, opts) do
          finalize(metrics, opts)
        else
          loop(
            genome,
            adapter_mod,
            adapter,
            next_observation,
            metrics,
            next_frames_left(frames_left),
            opts
          )
        end

      {:error, reason, _adapter} ->
        finalize(Map.merge(metrics, %{error: reason, misses: metrics.misses + 1}), opts)
    end
  end

  defp update_metrics(metrics, previous, current, opts) do
    {_ball_x, ball_y} = current.ball
    {previous_vx, _previous_vy} = previous.ball_velocity
    {vx, _vy} = current.ball_velocity
    alignment = 1.0 - min(abs(ball_y - current.left_paddle_y) / max(current.height / 2, 1), 1.0)

    hit? = previous_vx < 0 and vx > 0
    scored? = current.scores.left > metrics.left_score
    missed? = current.scores.right > metrics.right_score

    %{
      metrics
      | frames: metrics.frames + 1,
        hits: metrics.hits + if(hit?, do: 1, else: 0),
        misses: metrics.misses + if(missed?, do: 1, else: 0),
        score: metrics.score + if(scored?, do: 1, else: 0),
        left_score: current.scores.left,
        right_score: current.scores.right,
        fitness:
          metrics.fitness + reward(:frame_reward, opts, 1.0) +
            alignment * reward(:alignment_reward, opts, 0.25) +
            if(hit?, do: reward(:hit_reward, opts, 50.0), else: 0.0) +
            if(scored?, do: reward(:score_reward, opts, 100.0), else: 0.0) -
            if(missed?, do: reward(:miss_penalty, opts, 250.0), else: 0.0)
    }
  end

  defp finalize(metrics, opts) do
    metrics
    |> Map.update!(:fitness, &(&1 - metrics.misses * reward(:final_miss_penalty, opts, 100.0)))
    |> Map.take([:fitness, :frames, :hits, :misses, :score, :error])
  end

  defp halt_episode?(metrics, missed?, opts) do
    target_score = Keyword.get(opts, :target_score)
    target_max_misses = Keyword.get(opts, :target_max_misses)

    score_target_reached? =
      is_integer(target_score) and metrics.score >= target_score and
        (is_nil(target_max_misses) or metrics.misses <= target_max_misses)

    miss_limit_exceeded? =
      missed? and is_integer(target_max_misses) and metrics.misses > target_max_misses

    score_target_reached? or miss_limit_exceeded? or
      (missed? and Keyword.get(opts, :stop_on_miss?, true))
  end

  defp reward(key, opts, default), do: Keyword.get(opts, key, default) * 1.0

  defp next_frames_left(:infinity), do: :infinity
  defp next_frames_left(frames_left), do: frames_left - 1

  defp evaluate_many(genome, episodes, opts) do
    Enum.map(1..episodes, fn _episode -> evaluate_once(genome, opts) end)
  end

  defp aggregate_results(results) do
    episodes = length(results)

    metrics =
      [:fitness, :frames, :hits, :misses, :score]
      |> Map.new(fn key ->
        total = results |> Enum.map(&Map.get(&1, key, 0)) |> Enum.sum()
        {key, total / episodes}
      end)
      |> Map.put(:episodes, episodes)

    errors =
      results
      |> Enum.flat_map(fn
        %{error: error} -> [error]
        _result -> []
      end)

    if errors == [] do
      metrics
    else
      Map.put(metrics, :errors, errors)
    end
  end
end
