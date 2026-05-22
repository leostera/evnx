defmodule EvNXTest do
  use ExUnit.Case, async: true

  alias EvNX.{CLIHarness, Evaluator, Evolution, Genome, Mutation, NodeGene, Random}

  test "builds a fully connected XOR seed genome" do
    rng = Random.seed(42)
    {genome, _rng} = Genome.fully_connected(2, 1, rng)

    assert length(genome.inputs) == 2
    assert length(genome.outputs) == 1
    assert map_size(genome.nodes) == 3
    assert map_size(genome.edges) == 2
  end

  test "evaluates a known XOR network with Nx tensors" do
    genome = xor_solution_genome()
    %{fitness: fitness, loss: loss, predictions: predictions} = EvNX.Tasks.XOR.evaluate(genome)

    assert fitness > 3.9
    assert loss < 0.03

    assert [low_a, high_a, high_b, low_b] = predictions
    assert low_a < 0.1
    assert high_a > 0.9
    assert high_b > 0.9
    assert low_b < 0.1
  end

  test "add-node mutation preserves behavior immediately after splitting an edge" do
    rng = Random.seed(7)

    genome =
      Genome.new(1, 1, output_activation: :identity)
      |> Genome.connect({:input, 0}, {:output, 0}, 2.0)

    before = Evaluator.forward(genome, [3.0]) |> Nx.to_flat_list()
    {mutated, _rng} = Mutation.add_node(genome, rng, activations: [:identity])
    after_split = Evaluator.forward(mutated, [3.0]) |> Nx.to_flat_list()

    assert map_size(mutated.nodes) == 3
    assert length(Genome.enabled_edges(mutated)) == 2
    assert_in_delta hd(before), hd(after_split), 1.0e-6
  end

  test "one evolution step keeps population size and tracks the best candidate" do
    rng = Random.seed(11)
    seed_fun = &EvNX.Tasks.XOR.seed_genome(&1, [])
    fitness_fun = &EvNX.Tasks.XOR.evaluate/1

    {state, rng} = Evolution.initialize(8, rng, seed_fun, fitness_fun)

    {next, _rng} =
      Evolution.step(state, rng, fitness_fun,
        weight_mutation_rate: 1.0,
        per_weight_rate: 1.0,
        weight_step: 0.2,
        add_edge_rate: 0.2,
        add_node_rate: 0.2,
        activation_mutation_rate: 0.2
      )

    assert next.generation == 1
    assert length(next.candidates) == 8
    assert next.best.fitness >= 0.0
  end

  test "entropy injection preserves the best while refreshing the population" do
    rng = Random.seed(13)
    seed_fun = &EvNX.Tasks.XOR.seed_genome(&1, [])
    fitness_fun = &EvNX.Tasks.XOR.evaluate/1

    {state, rng} = Evolution.initialize(8, rng, seed_fun, fitness_fun)

    {injected, _rng} =
      Evolution.inject_entropy(state, rng, seed_fun, fitness_fun,
        elite_fraction: 0.25,
        fresh_fraction: 0.5,
        mutation_opts: [
          weight_mutation_rate: 1.0,
          per_weight_rate: 1.0,
          weight_step: 1.0,
          add_edge_rate: 0.5,
          add_node_rate: 0.5,
          activation_mutation_rate: 0.5
        ]
      )

    assert injected.generation == state.generation
    assert length(injected.candidates) == length(state.candidates)
    assert injected.best.fitness >= state.best.fitness
  end

  test "CLI harness parser errors do not crash verbatim output handling" do
    harness = %CLIHarness{pty: self(), owner: self()}
    send(self(), {:evnx_cli_harness_data, self(), "partial frame"})

    assert {:error, :timeout, :parser_state, ^harness} =
             CLIHarness.consume_until(harness, :parser_state,
               timeout_ms: 1,
               handler: fn _state, _data -> raise "parser failed" end,
               fallback: fn state -> {:error, :timeout, state} end
             )
  end

  defp xor_solution_genome do
    {genome, hidden_or} =
      Genome.new(2, 1, output_activation: :sigmoid)
      |> Genome.add_hidden(:sigmoid, -10.0)

    {genome, hidden_nand} = Genome.add_hidden(genome, :sigmoid, 30.0)

    genome
    |> Genome.connect({:input, 0}, hidden_or, 20.0)
    |> Genome.connect({:input, 1}, hidden_or, 20.0)
    |> Genome.connect({:input, 0}, hidden_nand, -20.0)
    |> Genome.connect({:input, 1}, hidden_nand, -20.0)
    |> Genome.connect(hidden_or, {:output, 0}, 20.0)
    |> Genome.connect(hidden_nand, {:output, 0}, 20.0)
    |> Genome.put_node(%NodeGene{
      id: {:output, 0},
      kind: :output,
      activation: :sigmoid,
      bias: -30.0
    })
  end
end
