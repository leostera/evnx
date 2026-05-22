defmodule EvNX.Activations do
  @moduledoc """
  Tensor activation functions available to node genes.
  """

  @type activation :: EvNX.NodeGene.activation()

  @spec names() :: [activation()]
  def names, do: [:identity, :tanh, :sigmoid, :relu, :gaussian, :sin, :cos]

  @spec apply(Nx.Tensor.t(), activation()) :: Nx.Tensor.t()
  def apply(value, :identity), do: value
  def apply(value, :tanh), do: Nx.tanh(value)
  def apply(value, :sigmoid), do: Nx.divide(1.0, Nx.add(1.0, Nx.exp(Nx.negate(value))))
  def apply(value, :relu), do: Nx.max(value, 0.0)
  def apply(value, :gaussian), do: value |> Nx.multiply(value) |> Nx.negate() |> Nx.exp()
  def apply(value, :sin), do: Nx.sin(value)
  def apply(value, :cos), do: Nx.cos(value)
end
