defmodule EvNX.Random do
  @moduledoc """
  Small functional wrapper around `:rand` state.

  Keeping random state explicit makes experiments reproducible and avoids the
  hidden process-local random behavior that made older Erlang systems hard to
  reason about.
  """

  @type state :: :rand.state()

  @spec seed(integer()) :: state()
  def seed(seed) when is_integer(seed) do
    a = positive(seed)
    b = positive(seed * 1_103_515_245 + 12_345)
    c = positive(seed * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407)

    :rand.seed_s(:exsss, {a, b, c})
  end

  @spec uniform(state()) :: {float(), state()}
  def uniform(state), do: :rand.uniform_s(state)

  @spec uniform(state(), number(), number()) :: {float(), state()}
  def uniform(state, min, max) when max >= min do
    {value, state} = uniform(state)
    {min + value * (max - min), state}
  end

  @spec chance(state(), float()) :: {boolean(), state()}
  def chance(state, probability) when probability <= 0.0, do: {false, state}
  def chance(state, probability) when probability >= 1.0, do: {true, state}

  def chance(state, probability) do
    {value, state} = uniform(state)
    {value <= probability, state}
  end

  @spec pick([term()], state()) :: {term(), state()}
  def pick([], _state), do: raise(ArgumentError, "cannot pick from an empty list")

  def pick(list, state) do
    {index, state} = :rand.uniform_s(length(list), state)
    {Enum.at(list, index - 1), state}
  end

  defp positive(value) do
    value
    |> abs()
    |> rem(4_294_967_295)
    |> max(1)
  end
end
