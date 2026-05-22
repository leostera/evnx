argv =
  case System.argv() do
    ["--" | rest] -> rest
    args -> args
  end

{opts, _argv, invalid} =
  OptionParser.parse(argv,
    strict: [
      population: :integer,
      generations: :integer,
      episodes: :integer,
      frames: :integer,
      forever: :boolean,
      minutes: :float,
      target_score: :integer,
      target_max_misses: :integer,
      plateau_generations: :integer,
      mutation_preset: :string,
      seed: :integer,
      stop_on_miss: :boolean,
      timeout: :integer,
      frame_reward: :float,
      alignment_reward: :float,
      hit_reward: :float,
      score_reward: :float,
      miss_penalty: :float,
      final_miss_penalty: :float,
      save: :string,
      load: :string,
      playback: :boolean,
      no_playback: :boolean
    ]
  )

if invalid != [] do
  raise ArgumentError, "invalid options: #{inspect(invalid)}"
end

population = Keyword.get(opts, :population, 24)
generations = Keyword.get(opts, :generations, 20)
episodes = Keyword.get(opts, :episodes, 1)
frames = Keyword.get(opts, :frames, 600)
forever? = Keyword.get(opts, :forever, false)
minutes = Keyword.get(opts, :minutes)
target_score = Keyword.get(opts, :target_score)
target_max_misses = Keyword.get(opts, :target_max_misses)
plateau_generations = Keyword.get(opts, :plateau_generations, 25)
mutation_preset = Keyword.get(opts, :mutation_preset, "steady")
seed = Keyword.get(opts, :seed, 42)
stop_on_miss? = Keyword.get(opts, :stop_on_miss, false)
timeout_ms = Keyword.get(opts, :timeout, 50)
default_save_path = Path.expand("pong_cli_best.term", __DIR__)
save_path = Keyword.get(opts, :save, default_save_path)
load_path = Keyword.get(opts, :load)
playback? = Keyword.get(opts, :playback, true) and not Keyword.get(opts, :no_playback, false)

reward_opts =
  Keyword.take(opts, [
    :frame_reward,
    :alignment_reward,
    :hit_reward,
    :score_reward,
    :miss_penalty,
    :final_miss_penalty
  ])

profiles = %{
  "steady" => [
    seed_opts: [],
    step: [
      elite_fraction: 0.2,
      weight_mutation_rate: 1.0,
      per_weight_rate: 0.9,
      weight_step: 0.35,
      add_edge_rate: 0.03,
      add_node_rate: 0.02,
      activation_mutation_rate: 0.02,
      activations: [:identity, :tanh, :sigmoid, :relu]
    ],
    entropy: [
      elite_fraction: 0.1,
      fresh_fraction: 0.65,
      survivor_pool_fraction: 0.4,
      mutation_opts: [
        weight_mutation_rate: 1.0,
        per_weight_rate: 1.0,
        weight_step: 1.5,
        add_edge_rate: 0.2,
        add_node_rate: 0.12,
        activation_mutation_rate: 0.12,
        activations: [:identity, :tanh, :sigmoid, :relu]
      ]
    ]
  ],
  "aggressive" => [
    seed_opts: [weight_range: {-2.5, 2.5}],
    step: [
      elite_fraction: 0.08,
      weight_mutation_rate: 1.0,
      per_weight_rate: 1.0,
      weight_step: 1.25,
      add_edge_rate: 0.22,
      add_node_rate: 0.12,
      activation_mutation_rate: 0.18,
      new_weight_range: {-3.0, 3.0},
      new_node_bias_range: {-1.0, 1.0},
      activations: [:identity, :tanh, :sigmoid, :relu, :gaussian, :sin, :cos]
    ],
    entropy: [
      elite_fraction: 0.04,
      fresh_fraction: 0.75,
      survivor_pool_fraction: 0.3,
      mutation_opts: [
        weight_mutation_rate: 1.0,
        per_weight_rate: 1.0,
        weight_step: 3.0,
        add_edge_rate: 0.4,
        add_node_rate: 0.25,
        activation_mutation_rate: 0.35,
        new_weight_range: {-4.0, 4.0},
        new_node_bias_range: {-2.0, 2.0},
        activations: [:identity, :tanh, :sigmoid, :relu, :gaussian, :sin, :cos]
      ]
    ]
  ]
}

profile =
  Map.get(profiles, mutation_preset) ||
    raise ArgumentError,
          "unknown --mutation-preset #{inspect(mutation_preset)}; expected one of #{inspect(Map.keys(profiles))}"

fitness_fun = fn genome ->
  EvNX.Tasks.PongCLI.evaluate(
    genome,
    [
      episodes: episodes,
      frames: frames,
      target_score: target_score,
      target_max_misses: target_max_misses,
      stop_on_miss?: stop_on_miss?,
      timeout_ms: timeout_ms
    ] ++ reward_opts
  )
end

checkpoint = fn candidate ->
  if candidate.metrics[:error] do
    IO.puts("skipped checkpoint for failed candidate error=#{inspect(candidate.metrics[:error])}")
  else
    File.mkdir_p!(Path.dirname(save_path))
    File.write!(save_path, :erlang.term_to_binary(candidate.genome))
    IO.puts("saved best genome to #{save_path}")
  end
end

best =
  if load_path do
    load_path
    |> File.read!()
    |> :erlang.binary_to_term()
  else
    rng = EvNX.Random.seed(seed)
    seed_fun = &EvNX.Tasks.PongCLI.seed_genome(&1, Keyword.fetch!(profile, :seed_opts))
    {state, rng} = EvNX.Evolution.initialize(population, rng, seed_fun, fitness_fun)

    state =
      if File.exists?(save_path) do
        incumbent_genome =
          save_path
          |> File.read!()
          |> :erlang.binary_to_term()

        incumbent_result = fitness_fun.(incumbent_genome)

        incumbent = %EvNX.Candidate{
          genome: incumbent_genome,
          fitness: incumbent_result.fitness,
          metrics: Map.delete(incumbent_result, :fitness)
        }

        if incumbent.metrics[:error] do
          IO.puts("ignored failed incumbent error=#{inspect(incumbent.metrics[:error])}")
          state
        else
          candidates =
            [incumbent | Enum.take(state.candidates, max(population - 1, 0))]
            |> Enum.sort_by(& &1.fitness, :desc)

          %{state | candidates: candidates, best: Enum.max_by([state.best, incumbent], & &1.fitness)}
        end
      else
        state
      end

    checkpoint.(state.best)

    deadline =
      if minutes do
        System.monotonic_time(:millisecond) + round(minutes * 60_000)
      end

    IO.puts(
      "training population=#{population} frames=#{frames} preset=#{mutation_preset} " <>
        "target_score=#{inspect(target_score)} target_max_misses=#{inspect(target_max_misses)} " <>
        "forever=#{forever?} minutes=#{inspect(minutes)}"
    )

    target_reached? = fn state ->
      score = state.best.metrics[:score] || 0
      misses = state.best.metrics[:misses] || 0

      is_integer(target_score) and score >= target_score and
        (is_nil(target_max_misses) or misses <= target_max_misses)
    end

    generation_stream =
      if deadline do
        Stream.iterate(1, &(&1 + 1))
      else
        if forever? do
          Stream.iterate(1, &(&1 + 1))
        else
          1..generations
        end
      end

    {state, _rng, _stale} =
      Enum.reduce_while(generation_stream, {state, rng, 0}, fn generation, {state, rng, stale} ->
        previous_best = state.best.fitness

        {state, rng} =
          EvNX.Evolution.step(state, rng, fitness_fun, Keyword.fetch!(profile, :step))

        stale =
          if state.best.fitness > previous_best + 1.0e-6 do
            0
          else
            stale + 1
          end

        IO.puts(
          "generation=#{generation} fitness=#{Float.round(state.best.fitness, 2)} " <>
            "frames=#{state.best.metrics[:frames]} hits=#{state.best.metrics[:hits]} " <>
            "misses=#{state.best.metrics[:misses]} score=#{state.best.metrics[:score]} " <>
            "stale=#{stale}"
        )

        checkpoint.(state.best)

        {state, rng, stale} =
          if plateau_generations > 0 and stale >= plateau_generations do
            {state, rng} =
              EvNX.Evolution.inject_entropy(state, rng, seed_fun, fitness_fun,
                Keyword.fetch!(profile, :entropy)
              )

            IO.puts(
              "entropy_injection=generation=#{generation} preserved_fitness=#{Float.round(state.best.fitness, 2)}"
            )

            checkpoint.(state.best)
            {state, rng, 0}
          else
            {state, rng, stale}
          end

        cond do
          target_reached?.(state) ->
            IO.puts(
              "target_reached=generation=#{generation} fitness=#{Float.round(state.best.fitness, 2)} " <>
                "score=#{state.best.metrics[:score]} misses=#{state.best.metrics[:misses]}"
            )

            {:halt, {state, rng, stale}}

          deadline && System.monotonic_time(:millisecond) >= deadline ->
            {:halt, {state, rng, stale}}

          true ->
            {:cont, {state, rng, stale}}
        end
      end)

    state.best.genome
  end

if playback? do
  IO.puts("playing best genome through pong-cli; press q to quit early")
  result = EvNX.Tasks.PongCLI.play(best, frames: frames, timeout_ms: max(timeout_ms, 1_000))
  IO.inspect(result, label: "playback result")
end
