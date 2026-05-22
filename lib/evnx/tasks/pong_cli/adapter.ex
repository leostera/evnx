defmodule EvNX.Tasks.PongCLI.Adapter do
  @moduledoc """
  PTY adapter for the installed `pong-cli` TUI.

  `pong-cli` has no machine-readable mode, so this adapter launches it in a
  pseudo-terminal, writes controls as keypresses, and parses screen updates.
  """

  alias EvNX.CLIHarness
  alias EvNX.Tasks.PongCLI.Screen

  defstruct [
    :harness,
    :cwd,
    :previous_snapshot,
    :last_snapshot,
    :last_observation,
    screen: nil,
    width: 80,
    height: 24,
    timeout_ms: 250,
    mirror?: false,
    keep_tmp?: false,
    frame: 0
  ]

  @type action :: :up | :down | :stay

  @spec start(keyword()) :: {:ok, struct()} | {:error, term()}
  def start(opts \\ []) do
    executable = Keyword.get(opts, :executable, System.find_executable("pong-cli") || "pong-cli")
    width = Keyword.get(opts, :width, 80)
    height = Keyword.get(opts, :height, 24)
    cwd = Keyword.get_lazy(opts, :cwd, fn -> make_tmp_dir!() end)
    File.mkdir_p!(cwd)
    File.write!(Path.join(cwd, "settings.ron"), settings_ron(width, height, opts))

    env =
      System.get_env()
      |> Map.put("TERM", "xterm-256color")

    with {:ok, harness} <-
           CLIHarness.start(executable, [],
             cwd: cwd,
             env: env,
             cols: width,
             rows: height,
             mirror?: Keyword.get(opts, :mirror?, false)
           ) do
      adapter = %__MODULE__{
        harness: harness,
        cwd: cwd,
        width: width,
        height: height,
        timeout_ms: Keyword.get(opts, :timeout_ms, 250),
        mirror?: Keyword.get(opts, :mirror?, false),
        keep_tmp?: Keyword.get(opts, :keep_tmp?, false),
        screen: Screen.new(width: width, height: height)
      }

      {:ok, adapter}
    end
  end

  @spec observe(struct(), keyword()) :: {:ok, map(), struct()} | {:error, term(), struct()}
  def observe(%__MODULE__{} = adapter, opts \\ []) do
    timeout_ms = Keyword.get(opts, :timeout_ms, adapter.timeout_ms)

    case CLIHarness.consume_until(adapter.harness, adapter,
           timeout_ms: timeout_ms,
           handler: &handle_output/2,
           fallback: &last_observation_or_timeout/1
         ) do
      {:ok, observation, adapter, _harness} -> {:ok, observation, adapter}
      {:error, reason, adapter, _harness} -> {:error, reason, adapter}
    end
  end

  @spec step(struct(), action(), keyword()) :: {:ok, map(), struct()} | {:error, term(), struct()}
  def step(%__MODULE__{} = adapter, action, opts \\ []) do
    :ok = CLIHarness.write(adapter.harness, key_for_action(action))
    observe(adapter, opts)
  end

  @spec close(struct()) :: :ok
  def close(%__MODULE__{} = adapter) do
    CLIHarness.close(adapter.harness, quit: "q", delay_ms: 20)

    unless adapter.keep_tmp? do
      File.rm_rf(adapter.cwd)
    end

    :ok
  end

  @spec key_for_action(action()) :: String.t()
  def key_for_action(:up), do: "w"
  def key_for_action(:down), do: "s"
  def key_for_action(:stay), do: ""

  defp handle_output(adapter, data) do
    screen = Screen.apply_data(adapter.screen, data)
    snapshot = Screen.snapshot(screen)
    adapter = %{adapter | screen: screen}

    if Screen.complete?(snapshot) do
      observation = Screen.observation(snapshot, adapter.last_snapshot)

      adapter = %{
        adapter
        | previous_snapshot: adapter.last_snapshot,
          last_snapshot: snapshot,
          last_observation: observation,
          frame: adapter.frame + 1
      }

      {:halt, observation, adapter}
    else
      {:cont, adapter}
    end
  end

  defp last_observation_or_timeout(adapter) do
    case adapter.last_observation do
      nil -> {:error, :timeout, adapter}
      observation -> {:ok, observation, adapter}
    end
  end

  defp make_tmp_dir! do
    root = Path.join(System.tmp_dir!(), "evnx_pong_cli")
    dir = Path.join(root, Integer.to_string(System.unique_integer([:positive])))
    File.mkdir_p!(dir)
    dir
  end

  defp settings_ron(width, height, opts) do
    update_delay_ms = Keyword.get(opts, :update_delay_ms, 1)
    frames_per_ball = Keyword.get(opts, :balls_amount, 1)
    spawn_delay_ms = Keyword.get(opts, :spawn_delay_ms, 0)
    paddle_size = Keyword.get(opts, :paddle_size, {2.0, 8.0})
    paddle_speed = Keyword.get(opts, :paddle_speed, 20.0)
    ball_size = Keyword.get(opts, :ball_size, {4.0, 2.0})
    ball_velocity = Keyword.get(opts, :ball_velocity, {20.0, 2.0})
    ball_velocity_increase = Keyword.get(opts, :ball_velocity_increase, {2.0, 2.0})

    """
    #![enable(implicit_some)]
    (
      update_delay_ms: #{update_delay_ms},
      room: (width: #{width}, height: #{height}),
      paddle: (
        size: (#{elem(paddle_size, 0)}, #{elem(paddle_size, 1)}),
        speed: #{paddle_speed},
        ai: (left: false, right: true, follow_padding_percent: 0.4),
      ),
      ball: (
        size: (#{elem(ball_size, 0)}, #{elem(ball_size, 1)}),
        velocity: (#{elem(ball_velocity, 0)}, #{elem(ball_velocity, 1)}),
        velocity_increase: (#{elem(ball_velocity_increase, 0)}, #{elem(ball_velocity_increase, 1)}),
        spawn_delay_ms: #{spawn_delay_ms},
        balls_amount: #{frames_per_ball},
        spawn_next_ball_in_ms: 5000,
        spawn_direction: (Random, RandomUpOrDown),
      ),
      score: (
        position_relative: (0.4, 0.2),
        reset_on_score: true,
      ),
      bindings: (
        quit: ["q", "Ctrl+c", "Esc"],
        paddle_left: (up: ["w"], down: ["s"]),
        paddle_right: (up: ["Up"], down: ["Down"]),
      ),
      chars: (
        empty: (
          character: ' ',
        ),
        paddle: (
          character: '#',
          style: (
            fg_color: Blue,
            bg_color: Blue,
          ),
        ),
        ball: (
          character: 'O',
          style: (
            fg_color: Red,
            bg_color: Red,
          ),
        ),
        score: (
          style: (
            fg_color: Green,
            attrs: [Bold],
          ),
        ),
        room: (
          border_horizontal: (
            character: '—',
            style: (
              fg_color: DarkGrey,
              bg_color: DarkGrey,
            ),
          ),
          border_vertical: (
            character: '|',
            style: (
              fg_color: DarkGrey,
              bg_color: DarkGrey,
            ),
          ),
          border_corner: (
            character: '+',
            style: (
              fg_color: DarkGrey,
              bg_color: DarkGrey,
            ),
          ),
        ),
      ),
    )
    """
  end
end
