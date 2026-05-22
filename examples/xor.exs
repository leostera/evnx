rng = EvNX.Random.seed(42)
seed_fun = &EvNX.Tasks.XOR.seed_genome(&1, [])
fitness_fun = &EvNX.Tasks.XOR.evaluate/1

{state, rng} = EvNX.Evolution.initialize(32, rng, seed_fun, fitness_fun)

{state, _rng} =
  EvNX.Evolution.run(state, rng, fitness_fun, 50,
    weight_mutation_rate: 1.0,
    per_weight_rate: 0.8,
    weight_step: 0.5,
    add_edge_rate: 0.1,
    add_node_rate: 0.05,
    activation_mutation_rate: 0.05
  )

IO.inspect(state.best.fitness, label: "best XOR fitness")
IO.inspect(state.best.metrics, label: "best XOR metrics")
