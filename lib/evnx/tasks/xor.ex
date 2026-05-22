defmodule EvNX.Tasks.XOR do
  @moduledoc """
  The first benchmark task for EvNX.

  XOR is intentionally tiny. It is useful because a purely linear model cannot
  solve it, so topology mutation has to create useful hidden structure.
  """

  alias EvNX.{Evaluator, Genome, Random}

  @cases [
    {[0.0, 0.0], 0.0},
    {[0.0, 1.0], 1.0},
    {[1.0, 0.0], 1.0},
    {[1.0, 1.0], 0.0}
  ]

  @spec cases() :: [{[float()], float()}]
  def cases, do: @cases

  @spec seed_genome(keyword()) :: Genome.t()
  def seed_genome(opts \\ []) do
    seed = Keyword.get(opts, :seed, 1)
    rng = Random.seed(seed)
    {genome, _rng} = seed_genome(rng, opts)
    genome
  end

  @spec seed_genome(Random.state(), keyword()) :: {Genome.t(), Random.state()}
  def seed_genome(rng, opts) do
    Genome.fully_connected(2, 1, rng,
      output_activation: Keyword.get(opts, :output_activation, :sigmoid),
      weight_range: Keyword.get(opts, :weight_range, {-2.0, 2.0})
    )
  end

  @spec evaluate(Genome.t()) :: %{fitness: float(), loss: float(), predictions: [float()]}
  def evaluate(%Genome{} = genome) do
    predictions =
      Enum.map(@cases, fn {input, _target} ->
        genome
        |> Evaluator.forward(input)
        |> Nx.to_flat_list()
        |> hd()
      end)

    squared_error =
      @cases
      |> Enum.zip(predictions)
      |> Enum.reduce(0.0, fn {{_input, target}, prediction}, acc ->
        error = target - prediction
        acc + error * error
      end)

    %{
      fitness: 4.0 - squared_error,
      loss: squared_error / length(@cases),
      predictions: predictions
    }
  end
end
