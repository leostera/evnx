defmodule EvNX.Tasks.PongCLIIntegrationTest do
  use ExUnit.Case, async: false

  @tag :integration
  test "launches pong-cli through the PTY adapter and observes a frame" do
    if is_nil(System.find_executable("pong-cli")) do
      flunk("pong-cli is not installed")
    end

    {:ok, adapter} = EvNX.Tasks.PongCLI.Adapter.start(width: 40, height: 16, timeout_ms: 1_000)

    try do
      assert {:ok, observation, _adapter} =
               EvNX.Tasks.PongCLI.Adapter.observe(adapter, timeout_ms: 1_000)

      assert length(observation.inputs) == 8
    after
      EvNX.Tasks.PongCLI.Adapter.close(adapter)
    end
  end
end
