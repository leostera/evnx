defmodule EvNX.Tasks.PongCLITest do
  use ExUnit.Case, async: true

  alias EvNX.Tasks.PongCLI
  alias EvNX.Tasks.PongCLI.Screen

  defmodule FakeAdapter do
    def start(opts) do
      observations =
        Keyword.fetch!(opts, :observations)
        |> Enum.map(&Map.put_new(&1, :scores, %{left: 0, right: 0}))

      {:ok, %{observations: observations, index: 0, closed?: false}}
    end

    def observe(%{observations: [observation | _]} = state, _opts), do: {:ok, observation, state}

    def step(%{observations: observations, index: index} = state, _action, _opts) do
      next_index = min(index + 1, length(observations) - 1)
      {:ok, Enum.at(observations, next_index), %{state | index: next_index}}
    end

    def close(_state), do: :ok
  end

  defmodule ExitingAdapter do
    def start(opts) do
      observations =
        Keyword.fetch!(opts, :observations)
        |> Enum.map(&Map.put_new(&1, :scores, %{left: 0, right: 0}))

      {:ok, %{observations: observations, index: 0}}
    end

    def observe(%{observations: [observation | _]} = state, _opts), do: {:ok, observation, state}

    def step(%{observations: observations, index: index} = state, _action, _opts) do
      next_index = index + 1

      if next_index < length(observations) do
        {:ok, Enum.at(observations, next_index), %{state | index: next_index}}
      else
        {:error, :done, state}
      end
    end

    def close(_state), do: :ok
  end

  test "maps neural output to paddle actions" do
    assert PongCLI.action_from_output(-0.3) == :up
    assert PongCLI.action_from_output(0.3) == :down
    assert PongCLI.action_from_output(0.0) == :stay
  end

  test "screen parser tracks cursor movement and extracts normalized observations" do
    screen =
      Screen.new(width: 10, height: 6)
      |> Screen.apply_data("\e[2J\e[2;2H#\e[3;2H#\e[3;5HO\e[2;9H#\e[3;9H#\e[2;5H7")

    snapshot = Screen.snapshot(screen)
    observation = Screen.observation(snapshot)

    assert snapshot.ball == {4.0, 2.0}
    assert snapshot.left_paddle == {1.0, 1.5}
    assert snapshot.right_paddle == {8.0, 1.5}
    assert snapshot.left_score == 7
    assert length(observation.inputs) == 8
  end

  test "screen observations infer ball velocity from previous snapshot" do
    previous =
      Screen.from_rows(["#   O   #", "#       #"], width: 9, height: 2) |> Screen.snapshot()

    current =
      Screen.from_rows(["#    O  #", "#       #"], width: 9, height: 2) |> Screen.snapshot()

    assert %{ball_velocity: velocity} = Screen.observation(current, previous)
    assert velocity == {1.0, 0.0}
  end

  test "screen parser buffers split UTF-8 characters across PTY chunks" do
    screen =
      Screen.new(width: 4, height: 1)
      |> Screen.apply_data(<<226, 128>>)

    assert screen.pending == <<226, 128>>

    screen = Screen.apply_data(screen, <<148, "O">>)

    assert screen.pending == ""
    assert screen.cells[{0, 0}] == "—"
    assert screen.cells[{1, 0}] == "O"
  end

  test "screen parser buffers split ANSI control sequences across PTY chunks" do
    screen =
      Screen.new(width: 6, height: 3)
      |> Screen.apply_data("\e[2;")
      |> Screen.apply_data("3H#")

    assert screen.pending == ""
    assert screen.cells[{2, 1}] == "#"
  end

  test "pong task evaluates against an adapter contract" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({2.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {1.0, 0.0}, 3.0, %{left: 0, right: 0})
    ]

    result =
      PongCLI.evaluate(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 3
      )

    assert result.frames == 3
    assert result.hits >= 1
    assert result.fitness > 0
  end

  test "pong task ends an episode when the parsed right score increases" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 1}),
      observation({2.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 1})
    ]

    result =
      PongCLI.evaluate(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 10
      )

    assert result.frames == 1
    assert result.misses == 1
    assert result.fitness < 0
  end

  test "pong task can continue live play after the parsed right score increases" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 1}),
      observation({2.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 1})
    ]

    result =
      PongCLI.evaluate(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 2,
        stop_on_miss?: false
      )

    assert result.frames == 2
    assert result.misses == 1
  end

  test "pong task halts when the target score is reached cleanly" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({5.0, 3.0}, {1.0, 0.0}, 3.0, %{left: 1, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 1, right: 1})
    ]

    result =
      PongCLI.evaluate(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 10,
        target_score: 1,
        target_max_misses: 0,
        stop_on_miss?: false
      )

    assert result.frames == 1
    assert result.score == 1
    assert result.misses == 0
  end

  test "pong task halts when a clean target score becomes impossible" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 1}),
      observation({5.0, 3.0}, {1.0, 0.0}, 3.0, %{left: 1, right: 1})
    ]

    result =
      PongCLI.evaluate(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 10,
        target_score: 1,
        target_max_misses: 0,
        stop_on_miss?: false
      )

    assert result.frames == 1
    assert result.score == 0
    assert result.misses == 1
  end

  test "pong task supports configurable scoring rewards" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({5.0, 3.0}, {1.0, 0.0}, 3.0, %{left: 1, right: 0})
    ]

    result =
      PongCLI.evaluate(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 1,
        frame_reward: 0.0,
        alignment_reward: 0.0,
        hit_reward: 0.0,
        score_reward: 1_000.0,
        miss_penalty: 0.0,
        final_miss_penalty: 0.0
      )

    assert result.fitness == 1_000.0
  end

  test "pong play mode keeps running after a miss by default" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 1}),
      observation({2.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 1})
    ]

    result =
      PongCLI.play(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 2
      )

    assert result.frames == 2
    assert result.misses == 1
  end

  test "pong play mode supports an unbounded frame loop" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 0})
    ]

    result =
      PongCLI.play(genome,
        adapter: ExitingAdapter,
        observations: observations,
        frames: :infinity
      )

    assert result.frames == 1
    assert result.error == :done
  end

  test "pong task can average fitness over multiple episodes" do
    genome = PongCLI.seed_genome(seed: 4)

    observations = [
      observation({4.0, 3.0}, {0.0, 0.0}, 3.0, %{left: 0, right: 0}),
      observation({3.0, 3.0}, {-1.0, 0.0}, 3.0, %{left: 0, right: 0})
    ]

    result =
      PongCLI.evaluate(genome,
        adapter: FakeAdapter,
        observations: observations,
        frames: 1,
        episodes: 3
      )

    assert result.episodes == 3
    assert result.frames == 1.0
    assert result.fitness > 0
  end

  defp observation(ball, velocity, left_paddle_y, scores) do
    %{
      inputs: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      ball: ball,
      ball_velocity: velocity,
      left_paddle_y: left_paddle_y,
      right_paddle_y: 3.0,
      scores: scores,
      width: 10,
      height: 6
    }
  end
end
