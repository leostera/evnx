defmodule EvNX.Genome do
  @moduledoc """
  A graph genome for an evolvable neural architecture.

  This first version supports directed acyclic feedforward graphs. Recurrent
  graphs can be added later as a separate evaluator instead of complicating the
  initial representation.
  """

  alias EvNX.{EdgeGene, NodeGene, Random}

  @type node_id :: NodeGene.id()
  @type edge_id :: non_neg_integer()

  @type t :: %__MODULE__{
          inputs: [node_id()],
          outputs: [node_id()],
          nodes: %{node_id() => NodeGene.t()},
          edges: %{edge_id() => EdgeGene.t()},
          next_node_id: non_neg_integer(),
          next_edge_id: non_neg_integer(),
          metadata: map()
        }

  defstruct inputs: [],
            outputs: [],
            nodes: %{},
            edges: %{},
            next_node_id: 0,
            next_edge_id: 0,
            metadata: %{}

  @spec new(pos_integer(), pos_integer(), keyword()) :: t()
  def new(input_count, output_count, opts \\ [])
      when input_count > 0 and output_count > 0 do
    output_activation = Keyword.get(opts, :output_activation, :sigmoid)

    inputs =
      for index <- 0..(input_count - 1) do
        id = {:input, index}
        {id, %NodeGene{id: id, kind: :input, activation: :identity}}
      end

    outputs =
      for index <- 0..(output_count - 1) do
        id = {:output, index}
        {id, %NodeGene{id: id, kind: :output, activation: output_activation}}
      end

    %__MODULE__{
      inputs: Enum.map(inputs, &elem(&1, 0)),
      outputs: Enum.map(outputs, &elem(&1, 0)),
      nodes: Map.new(inputs ++ outputs)
    }
  end

  @spec fully_connected(pos_integer(), pos_integer(), Random.state(), keyword()) ::
          {t(), Random.state()}
  def fully_connected(input_count, output_count, rng, opts \\ []) do
    weight_range = Keyword.get(opts, :weight_range, {-1.0, 1.0})
    genome = new(input_count, output_count, opts)

    Enum.reduce(genome.inputs, {genome, rng}, fn input_id, {genome, rng} ->
      Enum.reduce(genome.outputs, {genome, rng}, fn output_id, {genome, rng} ->
        {weight, rng} = random_weight(rng, weight_range)
        {connect(genome, input_id, output_id, weight), rng}
      end)
    end)
  end

  @spec add_hidden(t(), NodeGene.activation(), number()) :: {t(), node_id()}
  def add_hidden(%__MODULE__{} = genome, activation, bias \\ 0.0) do
    id = {:hidden, genome.next_node_id}
    node = %NodeGene{id: id, kind: :hidden, activation: activation, bias: bias / 1}

    {%__MODULE__{
       genome
       | nodes: Map.put(genome.nodes, id, node),
         next_node_id: genome.next_node_id + 1
     }, id}
  end

  @spec put_node(t(), NodeGene.t()) :: t()
  def put_node(%__MODULE__{} = genome, %NodeGene{id: id} = node) do
    %__MODULE__{genome | nodes: Map.put(genome.nodes, id, node)}
  end

  @spec connect(t(), node_id(), node_id(), number(), keyword()) :: t()
  def connect(%__MODULE__{} = genome, from, to, weight, opts \\ []) do
    ensure_node!(genome, from)
    ensure_node!(genome, to)

    edge = %EdgeGene{
      id: genome.next_edge_id,
      from: from,
      to: to,
      weight: weight / 1,
      enabled?: Keyword.get(opts, :enabled?, true)
    }

    %__MODULE__{
      genome
      | edges: Map.put(genome.edges, edge.id, edge),
        next_edge_id: genome.next_edge_id + 1
    }
  end

  @spec replace_edge(t(), EdgeGene.t()) :: t()
  def replace_edge(%__MODULE__{} = genome, %EdgeGene{id: id} = edge) do
    if Map.has_key?(genome.edges, id) do
      %__MODULE__{genome | edges: Map.put(genome.edges, id, edge)}
    else
      raise ArgumentError, "unknown edge id #{inspect(id)}"
    end
  end

  @spec enabled_edges(t()) :: [EdgeGene.t()]
  def enabled_edges(%__MODULE__{} = genome) do
    genome.edges
    |> Map.values()
    |> Enum.filter(& &1.enabled?)
    |> Enum.sort_by(& &1.id)
  end

  @spec incoming_edges(t(), node_id()) :: [EdgeGene.t()]
  def incoming_edges(%__MODULE__{} = genome, node_id) do
    genome
    |> enabled_edges()
    |> Enum.filter(&(&1.to == node_id))
  end

  @spec has_connection?(t(), node_id(), node_id()) :: boolean()
  def has_connection?(%__MODULE__{} = genome, from, to) do
    Enum.any?(genome.edges, fn {_id, edge} -> edge.from == from and edge.to == to end)
  end

  @spec topological_order(t()) :: [node_id()]
  def topological_order(%__MODULE__{} = genome) do
    node_ids = genome.nodes |> Map.keys() |> Enum.sort_by(&sort_key/1)
    edges = enabled_edges(genome)
    indegree = Map.new(node_ids, &{&1, 0})

    indegree =
      Enum.reduce(edges, indegree, fn edge, acc ->
        Map.update!(acc, edge.to, &(&1 + 1))
      end)

    outgoing = Enum.group_by(edges, & &1.from)

    queue =
      indegree
      |> Enum.filter(fn {_id, degree} -> degree == 0 end)
      |> Enum.map(&elem(&1, 0))
      |> Enum.sort_by(&sort_key/1)

    kahn(queue, outgoing, indegree, [])
    |> case do
      order when length(order) == map_size(genome.nodes) ->
        order

      _ ->
        raise ArgumentError, "genome contains a directed cycle"
    end
  end

  @spec possible_connections(t()) :: [{node_id(), node_id()}]
  def possible_connections(%__MODULE__{} = genome) do
    order = topological_order(genome)
    rank = order |> Enum.with_index() |> Map.new()

    for from <- order,
        to <- order,
        from != to,
        Map.fetch!(rank, from) < Map.fetch!(rank, to),
        genome.nodes[from].kind != :output,
        genome.nodes[to].kind != :input,
        not has_connection?(genome, from, to) do
      {from, to}
    end
  end

  defp random_weight(rng, {min, max}), do: Random.uniform(rng, min, max)

  defp ensure_node!(genome, id) do
    unless Map.has_key?(genome.nodes, id) do
      raise ArgumentError, "unknown node id #{inspect(id)}"
    end
  end

  defp kahn([], _outgoing, _indegree, acc), do: Enum.reverse(acc)

  defp kahn([id | queue], outgoing, indegree, acc) do
    {queue, indegree} =
      outgoing
      |> Map.get(id, [])
      |> Enum.reduce({queue, indegree}, fn edge, {queue, indegree} ->
        new_degree = Map.fetch!(indegree, edge.to) - 1
        indegree = Map.put(indegree, edge.to, new_degree)

        queue =
          if new_degree == 0 do
            [edge.to | queue] |> Enum.sort_by(&sort_key/1)
          else
            queue
          end

        {queue, indegree}
      end)

    kahn(queue, outgoing, indegree, [id | acc])
  end

  defp sort_key({:input, index}), do: {0, index}
  defp sort_key({:hidden, index}), do: {1, index}
  defp sort_key({:output, index}), do: {2, index}
end
