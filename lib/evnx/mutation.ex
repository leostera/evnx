defmodule EvNX.Mutation do
  @moduledoc """
  Topology and parameter mutation operators.
  """

  alias EvNX.{Activations, Genome, Random}

  @spec mutate(Genome.t(), Random.state(), keyword()) :: {Genome.t(), Random.state()}
  def mutate(%Genome{} = genome, rng, opts \\ []) do
    genome
    |> maybe(:weight_mutation_rate, &mutate_weights/3, rng, opts)
    |> then(fn {genome, rng} -> maybe(genome, :add_edge_rate, &add_edge/3, rng, opts) end)
    |> then(fn {genome, rng} -> maybe(genome, :add_node_rate, &add_node/3, rng, opts) end)
    |> then(fn {genome, rng} ->
      maybe(genome, :activation_mutation_rate, &mutate_activation/3, rng, opts)
    end)
  end

  @spec mutate_weights(Genome.t(), Random.state(), keyword()) :: {Genome.t(), Random.state()}
  def mutate_weights(%Genome{} = genome, rng, opts \\ []) do
    probability = Keyword.get(opts, :per_weight_rate, 0.8)
    scale = Keyword.get(opts, :weight_step, 1.0)

    {edges, rng} =
      genome.edges
      |> Enum.sort_by(fn {id, _edge} -> id end)
      |> Enum.map_reduce(rng, fn {id, edge}, rng ->
        {mutate?, rng} = Random.chance(rng, probability)

        if mutate? do
          {delta, rng} = Random.uniform(rng, -scale, scale)
          {{id, %{edge | weight: edge.weight + delta}}, rng}
        else
          {{id, edge}, rng}
        end
      end)

    {%Genome{genome | edges: Map.new(edges)}, rng}
  end

  @spec add_edge(Genome.t(), Random.state(), keyword()) :: {Genome.t(), Random.state()}
  def add_edge(%Genome{} = genome, rng, opts \\ []) do
    case Genome.possible_connections(genome) do
      [] ->
        {genome, rng}

      candidates ->
        weight_range = Keyword.get(opts, :new_weight_range, {-1.0, 1.0})
        {{from, to}, rng} = Random.pick(candidates, rng)
        {weight, rng} = Random.uniform(rng, elem(weight_range, 0), elem(weight_range, 1))
        {Genome.connect(genome, from, to, weight), rng}
    end
  end

  @spec add_node(Genome.t(), Random.state(), keyword()) :: {Genome.t(), Random.state()}
  def add_node(%Genome{} = genome, rng, opts \\ []) do
    enabled_edges = Genome.enabled_edges(genome)

    if enabled_edges == [] do
      {genome, rng}
    else
      {edge, rng} = Random.pick(enabled_edges, rng)
      {activation, rng} = Random.pick(Keyword.get(opts, :activations, Activations.names()), rng)
      bias_range = Keyword.get(opts, :new_node_bias_range, {0.0, 0.0})
      {bias, rng} = Random.uniform(rng, elem(bias_range, 0), elem(bias_range, 1))
      disabled = %{edge | enabled?: false}

      {genome, hidden_id} =
        genome
        |> Genome.replace_edge(disabled)
        |> Genome.add_hidden(activation, bias)

      genome =
        genome
        |> Genome.connect(edge.from, hidden_id, 1.0)
        |> Genome.connect(hidden_id, edge.to, edge.weight)

      {genome, rng}
    end
  end

  @spec mutate_activation(Genome.t(), Random.state(), keyword()) :: {Genome.t(), Random.state()}
  def mutate_activation(%Genome{} = genome, rng, opts \\ []) do
    mutable =
      genome.nodes
      |> Map.values()
      |> Enum.reject(&(&1.kind == :input))

    if mutable == [] do
      {genome, rng}
    else
      activations = Keyword.get(opts, :activations, Activations.names())
      {node, rng} = Random.pick(mutable, rng)

      case activations -- [node.activation] do
        [] ->
          {genome, rng}

        candidates ->
          {activation, rng} = Random.pick(candidates, rng)
          {Genome.put_node(genome, %{node | activation: activation}), rng}
      end
    end
  end

  defp maybe(genome, option, fun, rng, opts) do
    {apply?, rng} = Random.chance(rng, Keyword.get(opts, option, 0.0))

    if apply? do
      fun.(genome, rng, opts)
    else
      {genome, rng}
    end
  end
end
