defmodule EvNX.Evaluator do
  @moduledoc """
  Nx-backed phenotype evaluator for feedforward genomes.

  This evaluator intentionally favors clarity over compilation. It uses Nx
  scalar tensor operations while traversing the genome as Elixir data. Once the
  genome-to-matrix encoding settles, a second evaluator can JIT fixed-shape
  representations with EXLA.
  """

  alias EvNX.{Activations, Genome}

  @spec forward(Genome.t(), Enumerable.t()) :: Nx.Tensor.t()
  def forward(%Genome{} = genome, input) do
    values = input_values(genome, input)

    values =
      genome
      |> Genome.topological_order()
      |> Enum.reduce(values, fn node_id, values ->
        node = Map.fetch!(genome.nodes, node_id)

        if node.kind == :input do
          values
        else
          value =
            genome
            |> Genome.incoming_edges(node_id)
            |> Enum.reduce(Nx.tensor(node.bias, type: {:f, 32}), fn edge, acc ->
              source = Map.fetch!(values, edge.from)
              Nx.add(acc, Nx.multiply(source, edge.weight))
            end)
            |> Activations.apply(node.activation)

          Map.put(values, node_id, value)
        end
      end)

    genome.outputs
    |> Enum.map(&Map.fetch!(values, &1))
    |> Nx.stack()
  end

  @spec batch_forward(Genome.t(), Enumerable.t()) :: Nx.Tensor.t()
  def batch_forward(%Genome{} = genome, rows) do
    rows
    |> Enum.map(&forward(genome, &1))
    |> Nx.stack()
  end

  defp input_values(genome, input) do
    values =
      input
      |> Nx.tensor(type: {:f, 32})
      |> Nx.to_flat_list()

    if length(values) != length(genome.inputs) do
      raise ArgumentError,
            "expected #{length(genome.inputs)} inputs, got #{length(values)}"
    end

    genome.inputs
    |> Enum.zip(values)
    |> Map.new(fn {id, value} -> {id, Nx.tensor(value, type: {:f, 32})} end)
  end
end
