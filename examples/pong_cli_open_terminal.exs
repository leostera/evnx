argv =
  case System.argv() do
    ["--" | rest] -> rest
    args -> args
  end

repo = File.cwd!()

shell_quote = fn value ->
  "'" <> String.replace(value, "'", "'\"'\"'") <> "'"
end

args = Enum.map_join(argv, " ", shell_quote)

command =
  [
    "cd ",
    shell_quote.(repo),
    " && mix run examples/pong_cli_live.exs",
    if(args == "", do: "", else: " -- " <> args)
  ]
  |> IO.iodata_to_binary()

case :os.type() do
  {:unix, :darwin} ->
    script = """
    tell application "Terminal"
      activate
      do script #{inspect(command)}
    end tell
    """

    case System.cmd("osascript", ["-e", script]) do
      {_output, 0} ->
        IO.puts("opened pong-cli live AI in Terminal")

      {output, status} ->
        raise "failed to open Terminal (#{status}): #{output}"
    end

  _other ->
    IO.puts("Run this in a real terminal emulator:")
    IO.puts(command)
end
