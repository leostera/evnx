defmodule EvNX.EdgeGene do
  @moduledoc """
  A weighted directed connection between two node genes.
  """

  @type t :: %__MODULE__{
          id: non_neg_integer(),
          from: EvNX.NodeGene.id(),
          to: EvNX.NodeGene.id(),
          weight: float(),
          enabled?: boolean()
        }

  @enforce_keys [:id, :from, :to, :weight]
  defstruct [:id, :from, :to, :weight, enabled?: true]
end
