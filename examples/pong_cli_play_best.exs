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

path = Keyword.get(opts, :load, Path.expand("pong_cli_best.term", __DIR__))
frames = Keyword.get(opts, :frames, 1_800)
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

IO.puts(
  "playing #{path} through pong-cli at #{update_delay_ms}ms/tick; press Ctrl+C to stop early"
)

genome
|> EvNX.Tasks.PongCLI.play(play_opts)
|> IO.inspect(label: "playback result")
