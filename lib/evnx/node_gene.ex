defmodule EvNX.NodeGene do
  @moduledoc """
  A node in an evolvable neural architecture.

  Input nodes expose task inputs directly. Hidden and output nodes aggregate
  incoming edges, add their bias, and apply their activation.
  """

  @type kind :: :input | :hidden | :output
  @type activation :: :identity | :tanh | :sigmoid | :relu | :gaussian | :sin | :cos
  @type id ::
          {:input, non_neg_integer()}
          | {:hidden, non_neg_integer()}
          | {:output, non_neg_integer()}

  @type t :: %__MODULE__{
          id: id(),
          kind: kind(),
          activation: activation(),
          bias: float()
        }

  @enforce_keys [:id, :kind]
  defstruct [:id, :kind, activation: :identity, bias: 0.0]
end
