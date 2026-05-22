defmodule EvNX.Evolution do
  @moduledoc """
  A compact population loop for experiments.

  It is intentionally small: evaluate, keep elites, mutate selected parents,
  repeat. More advanced speciation and novelty mechanisms can be layered on
  without changing the genome or evaluator APIs.
  """

  alias EvNX.{Candidate, Genome, Mutation, Random}

  @type fitness_fun :: (Genome.t() -> number() | %{required(:fitness) => number()})
  @type seed_fun :: (Random.state() -> {Genome.t(), Random.state()})

  @type t :: %__MODULE__{
          generation: non_neg_integer(),
          candidates: [Candidate.t()],
          best: Candidate.t() | nil
        }

  defstruct generation: 0, candidates: [], best: nil

  @spec initialize(pos_integer(), Random.state(), seed_fun(), fitness_fun()) ::
          {t(), Random.state()}
  def initialize(size, rng, seed_fun, fitness_fun) when size > 0 do
    {genomes, rng} =
      Enum.map_reduce(1..size, rng, fn _index, rng ->
        seed_fun.(rng)
      end)

    state = %__MODULE__{candidates: evaluate_all(genomes, fitness_fun)}
    {%__MODULE__{state | best: best_of(state.candidates)}, rng}
  end

  @spec step(t(), Random.state(), fitness_fun(), keyword()) :: {t(), Random.state()}
  def step(%__MODULE__{} = state, rng, fitness_fun, opts \\ []) do
    size = length(state.candidates)
    elite_count = max(1, round(size * Keyword.get(opts, :elite_fraction, 0.1)))

    sorted = Enum.sort_by(state.candidates, & &1.fitness, :desc)
    elites = Enum.take(sorted, elite_count)
    parent_pool = Enum.take(sorted, max(elite_count, div(size, 2)))

    {children, rng} =
      1..max(size - elite_count, 0)//1
      |> Enum.map_reduce(rng, fn _index, rng ->
        {parent, rng} = Random.pick(parent_pool, rng)
        Mutation.mutate(parent.genome, rng, opts)
      end)

    candidates = elites ++ evaluate_all(children, fitness_fun)

    next = %__MODULE__{
      generation: state.generation + 1,
      candidates: Enum.sort_by(candidates, & &1.fitness, :desc),
      best: best_of([state.best | candidates] |> Enum.reject(&is_nil/1))
    }

    {next, rng}
  end

  @spec inject_entropy(t(), Random.state(), seed_fun(), fitness_fun(), keyword()) ::
          {t(), Random.state()}
  def inject_entropy(%__MODULE__{} = state, rng, seed_fun, fitness_fun, opts \\ []) do
    size = length(state.candidates)
    elite_count = max(1, round(size * Keyword.get(opts, :elite_fraction, 0.1)))
    fresh_fraction = Keyword.get(opts, :fresh_fraction, 0.5)
    survivor_pool_fraction = Keyword.get(opts, :survivor_pool_fraction, 0.5)

    sorted = Enum.sort_by(state.candidates, & &1.fitness, :desc)
    elites = Enum.take(sorted, elite_count)
    parent_pool = Enum.take(sorted, max(elite_count, round(size * survivor_pool_fraction)))

    open_slots = max(size - elite_count, 0)
    fresh_count = round(open_slots * fresh_fraction) |> min(open_slots)
    burst_count = open_slots - fresh_count

    {fresh, rng} =
      Enum.map_reduce(1..fresh_count//1, rng, fn _index, rng ->
        seed_fun.(rng)
      end)

    mutation_opts =
      Keyword.get(opts, :mutation_opts,
        weight_mutation_rate: 1.0,
        per_weight_rate: 1.0,
        weight_step: 1.5,
        add_edge_rate: 0.25,
        add_node_rate: 0.15,
        activation_mutation_rate: 0.15
      )

    {bursts, rng} =
      Enum.map_reduce(1..burst_count//1, rng, fn _index, rng ->
        {parent, rng} = Random.pick(parent_pool, rng)
        Mutation.mutate(parent.genome, rng, mutation_opts)
      end)

    candidates = elites ++ evaluate_all(fresh ++ bursts, fitness_fun)

    next = %__MODULE__{
      generation: state.generation,
      candidates: Enum.sort_by(candidates, & &1.fitness, :desc),
      best: best_of([state.best | candidates] |> Enum.reject(&is_nil/1))
    }

    {next, rng}
  end

  @spec run(t(), Random.state(), fitness_fun(), non_neg_integer(), keyword()) ::
          {t(), Random.state()}
  def run(state, rng, fitness_fun, generations, opts \\ [])

  def run(state, rng, _fitness_fun, 0, _opts), do: {state, rng}

  def run(state, rng, fitness_fun, generations, opts) when generations > 0 do
    {state, rng} = step(state, rng, fitness_fun, opts)
    run(state, rng, fitness_fun, generations - 1, opts)
  end

  defp evaluate_all(genomes, fitness_fun) do
    genomes
    |> Enum.map(&evaluate(&1, fitness_fun))
    |> Enum.sort_by(& &1.fitness, :desc)
  end

  defp evaluate(genome, fitness_fun) do
    case fitness_fun.(genome) do
      %{fitness: fitness} = metrics ->
        %Candidate{genome: genome, fitness: fitness, metrics: Map.delete(metrics, :fitness)}

      fitness when is_number(fitness) ->
        %Candidate{genome: genome, fitness: fitness}
    end
  end

  defp best_of(candidates), do: Enum.max_by(candidates, & &1.fitness)
end
