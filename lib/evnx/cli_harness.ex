defmodule EvNX.CLIHarness do
  @moduledoc """
  Generic pseudo-terminal harness for CLI-backed environments.

  The harness owns the process boundary:

  1. start a CLI program;
  2. optionally write its output verbatim to the host terminal;
  3. stream the same output into a parser callback;
  4. let callers run their model/controller;
  5. write controller inputs back to the CLI process;
  6. repeat.

  Domain adapters, such as `EvNX.Tasks.PongCLI.Adapter`, provide the parser and
  action mapping. This module only knows about PTYs and bytes.
  """

  @data_message :evnx_cli_harness_data
  @exit_message :evnx_cli_harness_exit

  defstruct [
    :pty,
    :owner,
    :cwd,
    mirror?: false
  ]

  @type t :: %__MODULE__{
          pty: pid(),
          owner: pid(),
          cwd: Path.t() | nil,
          mirror?: boolean()
        }

  @type handler :: (term(), binary() -> {:cont, term()} | {:halt, term(), term()})
  @type fallback :: (term() -> {:ok, term(), term()} | {:error, term(), term()})

  @spec start(Path.t(), [String.t()], keyword()) :: {:ok, t()} | {:error, term()}
  def start(executable, args \\ [], opts \\ []) do
    owner = self()
    mirror? = Keyword.get(opts, :mirror?, false)
    output_fun = Keyword.get(opts, :output_fun, &IO.binwrite(:stdio, &1))

    on_data = fn _, pty, data ->
      if mirror?, do: output_fun.(data)
      send(owner, {@data_message, pty, data})
    end

    on_exit = fn _, pty, exit_code, signal_code ->
      send(owner, {@exit_message, pty, exit_code, signal_code})
    end

    spawn_opts =
      opts
      |> Keyword.take([:cwd, :env, :cols, :rows])
      |> Keyword.merge(on_data: on_data, on_exit: on_exit)

    case spawn_pty(executable, args, spawn_opts) do
      {:ok, pty} ->
        {:ok,
         %__MODULE__{
           pty: pty,
           owner: owner,
           cwd: Keyword.get(opts, :cwd),
           mirror?: mirror?
         }}

      {:error, reason} ->
        {:error, reason}
    end
  end

  @spec write(t(), binary()) :: :ok | {:error, term()}
  def write(%__MODULE__{}, ""), do: :ok

  def write(%__MODULE__{} = harness, data) when is_binary(data) do
    ExPTY.write(harness.pty, data)
  end

  @spec consume_until(t(), term(), keyword()) ::
          {:ok, term(), term(), t()} | {:error, term(), term(), t()}
  def consume_until(%__MODULE__{} = harness, parser_state, opts) do
    timeout_ms = Keyword.fetch!(opts, :timeout_ms)
    handler = Keyword.fetch!(opts, :handler)
    fallback = Keyword.fetch!(opts, :fallback)
    handler_error = Keyword.get(opts, :handler_error, :continue)

    consume_until_deadline(
      harness,
      parser_state,
      handler,
      fallback,
      handler_error,
      monotonic_ms() + timeout_ms
    )
  end

  @spec close(t(), keyword()) :: :ok
  def close(%__MODULE__{} = harness, opts \\ []) do
    quit = Keyword.get(opts, :quit)
    signal = Keyword.get(opts, :signal, 15)
    delay_ms = Keyword.get(opts, :delay_ms, 20)

    if alive?(harness) do
      if is_binary(quit), do: _ = write(harness, quit)
      Process.sleep(delay_ms)
      _ = ExPTY.kill(harness.pty, signal)
    end

    :ok
  end

  @spec alive?(t()) :: boolean()
  def alive?(%__MODULE__{} = harness), do: is_pid(harness.pty) and Process.alive?(harness.pty)

  defp consume_until_deadline(
         harness,
         parser_state,
         handler,
         fallback,
         handler_error,
         deadline_ms
       ) do
    if monotonic_ms() >= deadline_ms do
      finish_with_fallback(harness, parser_state, fallback)
    else
      receive_until_deadline(harness, parser_state, handler, fallback, handler_error, deadline_ms)
    end
  end

  defp receive_until_deadline(
         harness,
         parser_state,
         handler,
         fallback,
         handler_error,
         deadline_ms
       ) do
    remaining = max(deadline_ms - monotonic_ms(), 0)

    receive do
      {@data_message, pty, data} when pty == harness.pty ->
        case apply_handler(handler, parser_state, data, handler_error) do
          {:cont, parser_state} ->
            consume_until_deadline(
              harness,
              parser_state,
              handler,
              fallback,
              handler_error,
              deadline_ms
            )

          {:halt, event, parser_state} ->
            {:ok, event, parser_state, harness}

          {:error, reason, parser_state} ->
            {:error, reason, parser_state, harness}
        end

      {@exit_message, pty, exit_code, signal_code} when pty == harness.pty ->
        {:error, {:exit, exit_code, signal_code}, parser_state, harness}
    after
      remaining ->
        finish_with_fallback(harness, parser_state, fallback)
    end
  end

  defp finish_with_fallback(harness, parser_state, fallback) do
    case fallback.(parser_state) do
      {:ok, event, parser_state} -> {:ok, event, parser_state, harness}
      {:error, reason, parser_state} -> {:error, reason, parser_state, harness}
    end
  end

  defp apply_handler(handler, parser_state, data, handler_error) do
    handler.(parser_state, data)
  rescue
    exception ->
      case handler_error do
        :continue ->
          {:cont, parser_state}

        :error ->
          {:error, {exception.__struct__, Exception.message(exception)}, parser_state}
      end
  catch
    kind, reason ->
      case handler_error do
        :continue -> {:cont, parser_state}
        :error -> {:error, {kind, reason}, parser_state}
      end
  end

  defp spawn_pty(executable, args, spawn_opts) do
    ExPTY.spawn(executable, args, spawn_opts)
  rescue
    exception ->
      {:error, {exception.__struct__, Exception.message(exception)}}
  catch
    :exit, reason ->
      {:error, {:exit, reason}}

    kind, reason ->
      {:error, {kind, reason}}
  end

  defp monotonic_ms, do: System.monotonic_time(:millisecond)
end
