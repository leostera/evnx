argv =
  case System.argv() do
    ["--" | rest] -> rest
    args -> args
  end

{opts, _argv, invalid} =
  OptionParser.parse(argv,
    strict: [
      frames: :integer,
      height: :integer,
      load: :string,
      timeout: :integer,
      update_delay: :integer,
      width: :integer
    ]
  )

if invalid != [] do
  raise ArgumentError, "invalid options: #{inspect(invalid)}"
end

terminal? =
  :standard_io
  |> :io.getopts()
  |> Keyword.get(:terminal, false)

unless terminal? do
  raise """
  pong_cli_live.exs needs a real terminal emulator.

  This command is currently running somewhere that shows raw PTY/ANSI bytes.
  From this environment, launch it with:

      mix run examples/pong_cli_open_terminal.exs
  """
end

path = Keyword.get(opts, :load, Path.expand("pong_cli_best.term", __DIR__))
frames = Keyword.get(opts, :frames, :infinity)
timeout_ms = Keyword.get(opts, :timeout, 1_000)
update_delay_ms = Keyword.get(opts, :update_delay, 50)

genome =
  path
  |> File.read!()
  |> :erlang.binary_to_term()

play_opts =
  [frames: frames, timeout_ms: timeout_ms, update_delay_ms: update_delay_ms]
  |> Keyword.merge(
    opts
    |> Keyword.take([:width, :height])
  )

_result = EvNX.Tasks.PongCLI.play(genome, play_opts)
:ok
