defmodule EvNX do
  @moduledoc """
  EvNX is an experimental toolkit for evolving neural network architectures on
  top of Elixir and Nx.

  The core split is deliberate:

    * genomes, mutation, selection, and experiment loops are plain Elixir data;
    * phenotype evaluation uses Nx tensors.

  That keeps topology evolution easy to inspect and test while leaving the
  numerical path ready for Nx/EXLA-oriented optimization.
  """

  @doc """
  Builds a small fully-connected seed genome for the XOR task.
  """
  def xor_seed_genome(opts \\ []),
    do: EvNX.Tasks.XOR.seed_genome(opts)
end
