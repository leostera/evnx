defmodule EvNX.Candidate do
  @moduledoc """
  A genome together with task evaluation results.
  """

  @type t :: %__MODULE__{
          genome: EvNX.Genome.t(),
          fitness: number(),
          metrics: map()
        }

  @enforce_keys [:genome, :fitness]
  defstruct [:genome, :fitness, metrics: %{}]
end
