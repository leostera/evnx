# EvNX

EvNX is an experimental Elixir/Nx project for evolving neural network
architectures.

It takes inspiration from DXNN2's neuroevolution loop, but starts from a clean
modern design:

- genomes are ordinary Elixir structs;
- mutation and selection are explicit data transformations;
- neural evaluation uses Nx tensors;
- task environments provide fitness feedback.

## First Milestone

The initial slice supports feedforward graph genomes, an XOR task, and a
`pong-cli` example that drives the TUI through a pseudo-terminal:

```elixir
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

state.best.fitness
```

Run examples with:

```sh
mix run examples/xor.exs
mix run examples/pong_cli.exs -- --population 24 --generations 20 --frames 600
mix run examples/pong_cli.exs -- --population 24 --minutes 30.0 --frames 600 --timeout 10 --plateau-generations 25 --episodes 1 --no-playback
mix run examples/pong_cli_open_terminal.exs
mix run examples/pong_cli_live.exs
mix run examples/pong_cli_play_best.exs
mix run examples/pong_cli_play_best.exs -- --frames 3600 --update-delay 16
mix run examples/pong_cli.exs -- --load examples/pong_cli_best.term --frames 600 --playback
```

The Pong example does not wait until the game fully ends to assign all fitness.
Each frame is parsed from the TUI and converted into ball, paddle, velocity, and
score observations. Fitness currently rewards:

- surviving another frame;
- keeping the controlled paddle aligned with the ball;
- inferred paddle returns, detected when the ball reverses horizontal direction;
- parsed score increases for the controlled side;
- parsed score increases for the opponent as misses and penalties.

The included `examples/pong_cli_best.term` is a small follow-ball baseline so
playback works immediately. Training writes its best genome there by default,
unless `--save` points somewhere else.

## CLI Harness

`EvNX.CLIHarness` is the reusable boundary for terminal-backed environments. It:

- starts a CLI program in a pseudo-terminal;
- writes CLI output verbatim to the host terminal when mirroring is enabled;
- streams the same output bytes into a domain parser;
- lets the task adapter run the network from parsed observations;
- writes generated inputs back into the CLI process;
- repeats until the task window ends or the CLI exits.

`EvNX.Tasks.PongCLI.Adapter` is the Pong-specific layer on top of that harness:
it parses the terminal screen into ball, paddle, velocity, and score
observations, then maps network outputs to `w`/`s` keypresses.

`examples/pong_cli_live.exs` must run inside a real terminal emulator. If your
runner displays raw ANSI/PTY escape text, use `examples/pong_cli_open_terminal.exs`
on macOS to open a Terminal window and run the live AI there.

## Roadmap

- Add recurrent genome evaluation.
- Add speciation and novelty preservation.
- Add Axon/Nx graph export for fixed-shape phenotypes.
- Add richer control tasks beyond XOR.
- Add checkpointing and experiment telemetry.
