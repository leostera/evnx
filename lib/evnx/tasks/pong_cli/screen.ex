defmodule EvNX.Tasks.PongCLI.Screen do
  @moduledoc """
  Minimal virtual terminal for `pong-cli` frames.

  The adapter feeds PTY data into this module. It understands the subset of
  ANSI control sequences emitted by crossterm for cursor movement, screen
  clearing, and styling, then exposes ball/paddle/score positions as data.
  """

  defmodule Snapshot do
    @moduledoc false

    @type t :: %__MODULE__{
            ball: {number(), number()} | nil,
            left_paddle: {number(), number()} | nil,
            right_paddle: {number(), number()} | nil,
            left_score: non_neg_integer(),
            right_score: non_neg_integer(),
            width: pos_integer(),
            height: pos_integer()
          }

    defstruct [
      :ball,
      :left_paddle,
      :right_paddle,
      :width,
      :height,
      left_score: 0,
      right_score: 0
    ]
  end

  @type cell :: {non_neg_integer(), non_neg_integer()}

  @type t :: %__MODULE__{
          width: pos_integer(),
          height: pos_integer(),
          cursor: cell(),
          cells: %{cell() => String.t()},
          chars: map(),
          pending: binary()
        }

  defstruct width: 80,
            height: 24,
            cursor: {0, 0},
            cells: %{},
            chars: %{ball: "O", paddle: "#", empty: " "},
            pending: ""

  @spec new(keyword()) :: t()
  def new(opts \\ []) do
    %__MODULE__{
      width: Keyword.get(opts, :width, 80),
      height: Keyword.get(opts, :height, 24),
      chars: Keyword.get(opts, :chars, %{ball: "O", paddle: "#", empty: " "})
    }
  end

  @spec from_rows([String.t()], keyword()) :: t()
  def from_rows(rows, opts \\ []) do
    height = length(rows)
    width = rows |> Enum.map(&String.length/1) |> Enum.max(fn -> 0 end)

    screen =
      opts
      |> Keyword.put_new(:width, width)
      |> Keyword.put_new(:height, height)
      |> new()

    cells =
      rows
      |> Enum.with_index()
      |> Enum.flat_map(fn {row, y} ->
        row
        |> String.graphemes()
        |> Enum.with_index()
        |> Enum.map(fn {char, x} -> {{x, y}, char} end)
      end)
      |> Map.new()

    %{screen | cells: cells}
  end

  @spec apply_data(t(), binary()) :: t()
  def apply_data(%__MODULE__{} = screen, data) when is_binary(data) do
    parse(screen.pending <> data, %{screen | pending: ""})
  end

  @spec snapshot(t()) :: Snapshot.t()
  def snapshot(%__MODULE__{} = screen) do
    ball = centroid(find_cells(screen, screen.chars.ball))
    paddle_cells = find_cells(screen, screen.chars.paddle)

    {left_cells, right_cells} =
      Enum.split_with(paddle_cells, fn {x, _y} -> x < screen.width / 2 end)

    %Snapshot{
      ball: ball,
      left_paddle: centroid(left_cells),
      right_paddle: centroid(right_cells),
      left_score: score_at(screen, :left),
      right_score: score_at(screen, :right),
      width: screen.width,
      height: screen.height
    }
  end

  @spec complete?(Snapshot.t()) :: boolean()
  def complete?(%Snapshot{} = snapshot) do
    not is_nil(snapshot.ball) and not is_nil(snapshot.left_paddle) and
      not is_nil(snapshot.right_paddle)
  end

  @spec observation(Snapshot.t(), Snapshot.t() | nil) :: map()
  def observation(%Snapshot{} = snapshot, previous_snapshot \\ nil) do
    {ball_x, ball_y} = snapshot.ball || {snapshot.width / 2, snapshot.height / 2}
    {_left_x, left_y} = snapshot.left_paddle || {1, snapshot.height / 2}
    {_right_x, right_y} = snapshot.right_paddle || {snapshot.width - 2, snapshot.height / 2}

    {prev_ball_x, prev_ball_y} =
      case previous_snapshot do
        %Snapshot{ball: {x, y}} -> {x, y}
        _ -> {ball_x, ball_y}
      end

    velocity_x = ball_x - prev_ball_x
    velocity_y = ball_y - prev_ball_y
    half_height = max(snapshot.height / 2, 1)
    half_width = max(snapshot.width / 2, 1)

    %{
      inputs: [
        scale(ball_x, snapshot.width),
        scale(ball_y, snapshot.height),
        clamp(velocity_x / half_width),
        clamp(velocity_y / half_height),
        scale(left_y, snapshot.height),
        scale(right_y, snapshot.height),
        clamp((ball_y - left_y) / half_height),
        clamp((ball_x - 1) / max(snapshot.width - 2, 1))
      ],
      ball: {ball_x, ball_y},
      ball_velocity: {velocity_x, velocity_y},
      left_paddle_y: left_y,
      right_paddle_y: right_y,
      scores: %{left: snapshot.left_score, right: snapshot.right_score},
      width: snapshot.width,
      height: snapshot.height
    }
  end

  defp parse(<<>>, screen), do: screen

  defp parse(<<"\e[", rest::binary>> = data, screen) do
    case take_csi(rest, "") do
      {:ok, params, final, rest} ->
        parse(rest, apply_csi(screen, params, final))

      :more ->
        %{screen | pending: data}
    end
  end

  defp parse(<<"\e">>, screen), do: %{screen | pending: "\e"}
  defp parse(<<"\e", rest::binary>>, screen), do: parse(rest, screen)

  defp parse(<<"\r", rest::binary>>, screen),
    do: parse(rest, %{screen | cursor: {0, elem(screen.cursor, 1)}})

  defp parse(<<"\n", rest::binary>>, screen), do: parse(rest, newline(screen))

  defp parse(<<char::utf8, rest::binary>>, screen) do
    parse(rest, put_char(screen, <<char::utf8>>))
  end

  defp parse(data, screen) do
    case :unicode.characters_to_binary(data, :utf8, :utf8) do
      {:incomplete, "", ^data} ->
        %{screen | pending: data}

      _invalid_or_mixed ->
        <<_invalid, rest::binary>> = data
        parse(rest, screen)
    end
  end

  defp take_csi(<<final, rest::binary>>, acc) when final in ?@..?~ do
    {:ok, acc, <<final>>, rest}
  end

  defp take_csi(<<byte, rest::binary>>, acc), do: take_csi(rest, <<acc::binary, byte>>)
  defp take_csi(<<>>, _acc), do: :more

  defp apply_csi(screen, params, final) when final in ["H", "f"] do
    [row, col] = parse_cursor_params(params)

    %{
      screen
      | cursor:
          {clamp_int(col - 1, 0, screen.width - 1), clamp_int(row - 1, 0, screen.height - 1)}
    }
  end

  defp apply_csi(screen, _params, "J"), do: %{screen | cells: %{}, cursor: {0, 0}}
  defp apply_csi(screen, _params, _final), do: screen

  defp parse_cursor_params(params) do
    params =
      params
      |> String.trim_leading("?")
      |> String.split(";")
      |> Enum.map(fn value ->
        case Integer.parse(value) do
          {int, _} -> int
          :error -> 1
        end
      end)

    case params do
      [row, col | _] -> [row, col]
      [row] -> [row, 1]
      _ -> [1, 1]
    end
  end

  defp newline(screen) do
    {x, y} = screen.cursor
    %{screen | cursor: {x, clamp_int(y + 1, 0, screen.height - 1)}}
  end

  defp put_char(screen, char) do
    {x, y} = screen.cursor

    cells =
      if char == screen.chars.empty do
        Map.delete(screen.cells, {x, y})
      else
        Map.put(screen.cells, {x, y}, char)
      end

    %{screen | cells: cells, cursor: {clamp_int(x + 1, 0, screen.width - 1), y}}
  end

  defp find_cells(screen, char) do
    screen.cells
    |> Enum.filter(fn {_coord, value} -> value == char end)
    |> Enum.map(&elem(&1, 0))
  end

  defp centroid([]), do: nil

  defp centroid(cells) do
    {sum_x, sum_y} =
      Enum.reduce(cells, {0, 0}, fn {x, y}, {sum_x, sum_y} -> {sum_x + x, sum_y + y} end)

    {sum_x / length(cells), sum_y / length(cells)}
  end

  defp score_at(screen, side) do
    x =
      case side do
        :left -> round(screen.width * 0.4)
        :right -> screen.width - round(screen.width * 0.4)
      end

    y = round(screen.height * 0.2)
    read_digits(screen, x, y, "")
  end

  defp read_digits(screen, x, y, acc) do
    case Map.get(screen.cells, {x, y}, screen.chars.empty) do
      digit when digit in ~w(0 1 2 3 4 5 6 7 8 9) ->
        read_digits(screen, x + 1, y, acc <> digit)

      _ ->
        case Integer.parse(acc) do
          {int, _} -> int
          :error -> 0
        end
    end
  end

  defp scale(value, max) when max > 0, do: clamp(value / max * 2.0 - 1.0)
  defp scale(_value, _max), do: 0.0

  defp clamp(value) when value < -1.0, do: -1.0
  defp clamp(value) when value > 1.0, do: 1.0
  defp clamp(value), do: value

  defp clamp_int(value, min, _max) when value < min, do: min
  defp clamp_int(value, _min, max) when value > max, do: max
  defp clamp_int(value, _min, _max), do: value
end
