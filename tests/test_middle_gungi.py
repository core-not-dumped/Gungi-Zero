"""미들 군의(7x7)와 손패 놓기. 판은 텍스트 렌더로 읽는다.

놓을 수 있는 칸과 새 말의 이동을 사람이 검토하는 예는 `tests/middle_fixtures.py` 에 있다.
"""

import hashlib
import pickle
import random
from dataclasses import replace

import numpy as np
import pytest

from ai.random_play import play_random_episode
from engine.position import Position
from games.base import Outcome, Player
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import (
    MINI_GUNGI,
    EndReason,
    Gungi,
    GungiDrop,
    GungiPosition,
    PieceType,
    Placement,
    VariantConfig,
)
from games.nano_gungi import NANO_GUNGI

INITIAL = """\
     a       b       c       d       e       f       g
 7   .      ▽忍     ▽中     ▽帥     ▽大     ▽忍      .
 6  ▽兵      .      ▽侍     ▽槍     ▽侍      .      ▽兵
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2  ▲兵      .      ▲侍     ▲槍     ▲侍      .      ▲兵
 1   .      ▲忍     ▲大     ▲帥     ▲中     ▲忍      .
손패: ▲小槍馬 ▽小槍馬
차례: ▲   ply: 0
"""

GAME = Gungi(MIDDLE_GUNGI)


def play(game: Gungi, position: GungiPosition, *moves: str) -> GungiPosition:
    for move in moves:
        position = game.apply_move(position, game.parse_move(move))
    return position


def notation(game: Gungi, position: GungiPosition) -> list[str]:
    return [game.render_move(move) for move in game.legal_moves(position)]


def test_the_game_starts_from_the_agreed_setup_and_hands() -> None:
    assert GAME.render(GAME.initial_position()) == INITIAL
    assert MIDDLE_GUNGI.move_limit == 300
    assert MIDDLE_GUNGI.repetition_limit == 3
    assert MIDDLE_GUNGI.max_tier == 2


def test_the_initial_position_is_its_own_half_turn() -> None:
    position = GAME.initial_position()
    turned = GungiPosition(position.engine_position.rotated())
    assert GAME.render(turned) == GAME.render(position).replace("차례: ▲", "차례: ▽")


# --- 수의 번호 (ADR-0013) ------------------------------------------------------------------------


def test_the_action_space_adds_drops_after_the_board_moves() -> None:
    assert GAME.action_space_size == 4949
    # 옮기기는 49 x 49 x 2 = 4,802 개이고 놓기는 4,802 + 종류 x 49 + 도착 칸이다. c3 은 16번 칸이다.
    assert GAME.action_index(GAME.parse_move("a1-b1")) == 1
    assert GAME.action_index(GAME.parse_move("g7-g7^")) == 4801
    assert GAME.action_index(GAME.parse_move("小*c3")) == 4802 + 16
    assert GAME.action_index(GAME.parse_move("槍*c3")) == 4802 + 49 + 16
    assert GAME.action_index(GAME.parse_move("馬*c3")) == 4802 + 98 + 16


def test_every_action_index_is_one_move_and_one_notation() -> None:
    texts = set()
    for index in range(GAME.action_space_size):
        move = GAME.move_from_action_index(index)
        text = GAME.render_move(move)
        texts.add(text)
        assert GAME.action_index(move) == index
        assert GAME.parse_move(text) == move
    assert len(texts) == 4949
    for index in (-1, 4949):
        with pytest.raises(ValueError):
            GAME.move_from_action_index(index)


def test_the_half_turn_moves_only_the_target_of_a_drop() -> None:
    position = play(GAME, GAME.initial_position(), "a2-a3")
    assert position.player is Player.SECOND
    index = GAME.action_index(GAME.parse_move("馬*c6"))
    carried = GAME.to_canonical_action_index(position, index)
    assert GAME.render_move(GAME.move_from_action_index(carried)) == "馬*e2"
    assert GAME.from_canonical_action_index(position, carried) == index


@pytest.mark.parametrize("text", ["兵*c3", "小*h1", "小*c8", "小*c3^", "小-c3", "*c3", "小c3"])
def test_a_drop_that_cannot_be_written_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        GAME.parse_move(text)


def test_a_variant_without_hands_has_no_drops() -> None:
    game = Gungi(MINI_GUNGI)
    with pytest.raises(ValueError):
        game.parse_move("槍*c3")
    with pytest.raises(ValueError):
        game.action_index(GungiDrop(PieceType.LANCE, 12))


@pytest.mark.parametrize(
    "drop",
    [
        GungiDrop(PieceType.NINJA, 3),
        GungiDrop(PieceType.RIDER, 49),
        GungiDrop(PieceType.RIDER, -1),
    ],
)
def test_a_drop_outside_the_action_space_has_no_index(drop: GungiDrop) -> None:
    with pytest.raises(ValueError):
        GAME.action_index(drop)


def test_the_log_notation_never_marks_a_drop_as_a_capture() -> None:
    drop = GAME.parse_move("小*c2")
    assert GAME.render_log_move(GAME.initial_position(), drop) == "小*c2"


# --- 글 표기 -------------------------------------------------------------------------------------


def test_the_hands_are_read_back() -> None:
    position = play(GAME, GAME.initial_position(), "小*b2", "槍*a6", "槍*c2", "馬*b6", "馬*e2")
    text = GAME.render(position)
    assert "손패: ▲- ▽小\n" in text
    assert GAME.render(GAME.parse(text)) == text
    assert GAME.board_key(GAME.parse(text)) == GAME.board_key(position)


def test_the_order_in_which_a_hand_is_written_does_not_matter() -> None:
    shuffled = INITIAL.replace("▲小槍馬", "▲馬小槍")
    assert GAME.parse(shuffled) == GAME.parse(INITIAL)


@pytest.mark.parametrize(
    "line",
    [
        "손패: ▲小小 ▽-",  # 처음보다 많다
        "손패: ▲兵 ▽-",  # 손패에 없는 종류
        "손패: ▲王 ▽-",
        "손패: ▽- ▲-",  # 순서
        "손패: ▲小槍馬",
        "손패: ▲ ▽",
        "손패 ▲- ▽-",
    ],
)
def test_hands_that_cannot_exist_are_refused(line: str) -> None:
    with pytest.raises(ValueError):
        GAME.parse(INITIAL.replace("손패: ▲小槍馬 ▽小槍馬", line))


def test_the_hand_line_is_required() -> None:
    with pytest.raises(ValueError):
        GAME.parse(INITIAL.replace("손패: ▲小槍馬 ▽小槍馬\n", ""))


def test_a_piece_of_another_variant_is_refused() -> None:
    game = Gungi(MINI_GUNGI)
    text = game.render(game.initial_position())
    with pytest.raises(ValueError):
        game.parse(text.replace("▲大", "▲中"))


# --- 국면 ----------------------------------------------------------------------------------------


def test_a_dropped_and_captured_piece_does_not_bring_the_position_back() -> None:
    # ▲ 가 d3 에 小 를 놓고 ▽槍 이 잡은 뒤 제자리로 돌아간다. 판은 처음과 같고 손패만 다르다.
    start = GAME.parse("""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .      ▽槍      .       .       .
 4   .       .       .       .       .       .       .
 3  ▲兵      .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小槍馬 ▽小槍馬
차례: ▲   ply: 0
""")
    after = play(GAME, start, "小*d3", "d5-d3", "a3-a2", "d3-d2", "a2-a3")
    after = play(GAME, after, "d2-d3", "a3-a4", "d3-d4", "a4-a3", "d4-d5")

    def board(position: GungiPosition) -> str:
        return GAME.render(position).split("손패:")[0]

    assert board(after) == board(start)
    assert after.player is start.player
    assert GAME.board_key(after) != GAME.board_key(start)
    assert after.engine_position.earlier_occurrences == 0
    assert GAME.encode(after)[-2].max() == 0.0


def test_the_same_board_and_hands_a_third_time_is_a_draw() -> None:
    position = play(GAME, GAME.initial_position(), "小*b2", "a6-a5")
    round_trip = ("g2-g3", "g6-g5", "g3-g2", "g5-g6")
    position = play(GAME, position, *round_trip, *round_trip[:3])
    assert GAME.outcome(position) is None
    position = play(GAME, position, round_trip[3])
    assert GAME.end_reason(position) is EndReason.REPETITION
    assert GAME.outcome(position) is Outcome.DRAW


def test_positions_that_differ_only_in_the_hands_are_different() -> None:
    full = GAME.parse(INITIAL)
    fewer = GAME.parse(INITIAL.replace("▲小槍馬", "▲槍馬"))
    assert full != fewer
    assert GAME.board_key(full) != GAME.board_key(fewer)
    # 같은 엔진에 번갈아 물어도 답이 섞이지 않는다.
    for _ in range(2):
        assert "小*b2" in notation(GAME, full)
        assert "小*b2" not in notation(GAME, fewer)


def test_boards_with_different_hands_do_not_share_a_remembered_answer() -> None:
    # 해시가 우연히 같은 두 국면을 흉내 낸다.
    full = GAME.parse(INITIAL)
    fewer = GAME.parse(INITIAL.replace("▲小槍馬", "▲槍馬"))
    object.__setattr__(fewer.engine_position, "board_key_hash", full.engine_position.board_key_hash)
    game = Gungi(MIDDLE_GUNGI)
    assert "小*b2" in notation(game, full)
    assert "小*b2" not in notation(game, fewer)


def test_the_half_turn_swaps_the_hands() -> None:
    position = play(GAME, GAME.initial_position(), "小*b2", "a6-a5", "g2-g3")
    canonical = GAME.canonical(position)
    assert "손패: ▲小槍馬 ▽槍馬\n" in GAME.render(canonical)
    back = GungiPosition(canonical.engine_position.rotated())
    assert back == position


def test_hands_survive_pickling() -> None:
    position = play(GAME, GAME.initial_position(), "小*b2", "槍*a6", "a2-a3")
    restored = pickle.loads(pickle.dumps(position))
    assert restored == position
    assert hash(restored) == hash(position)
    assert GAME.render(restored) == GAME.render(position)


def test_a_path_on_which_pieces_appear_is_refused() -> None:
    # 놓으면 판의 말과 손패의 말을 더한 수는 그대로다. 손패가 줄지 않고 말이 나타날 수는 없다.
    after = play(GAME, GAME.initial_position(), "小*b2").engine_position
    before = GAME.initial_position().engine_position
    with pytest.raises(ValueError):
        Position(after.board, after.side, 1, before, before.hands)


# --- 놓기와 끝나는 규칙 ---------------------------------------------------------------------------


def test_a_drop_uses_up_one_piece_of_the_hand() -> None:
    position = play(GAME, GAME.initial_position(), "小*b2")
    assert GAME.hand(position, Player.FIRST) == (
        (PieceType.LANCE, "槍"),
        (PieceType.RIDER, "馬"),
    )
    assert [symbol for _, symbol in GAME.hand(position, Player.SECOND)] == ["小", "槍", "馬"]
    later = play(GAME, position, "a6-a5")
    assert not [text for text in notation(GAME, later) if text.startswith("小*")]
    with pytest.raises(ValueError):
        play(GAME, later, "小*c1")


def test_a_captured_piece_does_not_go_to_a_hand() -> None:
    position = GAME.parse("""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▽馬      .       .       .
 3   .       .       .      ▲槍      .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小 ▽-
차례: ▲   ply: 10
""")
    after = play(GAME, position, "d3-d4")
    assert "손패: ▲小 ▽-\n" in GAME.render(after)


def test_two_pieces_of_a_kind_make_one_move_each_time() -> None:
    game = Gungi(replace(MIDDLE_GUNGI, hand=(PieceType.MAJOR_GENERAL, PieceType.MAJOR_GENERAL)))
    position = game.initial_position()
    texts = notation(game, position)
    assert "小*b2" in texts
    assert len(texts) == len(set(texts))
    assert game.encode(position)[36].max() == 1.0
    position = play(game, position, "小*b2", "a6-a5")
    assert game.encode(position)[36].max() == 0.5
    position = play(game, position, "小*f2", "a5-a6")
    assert game.encode(position)[36].max() == 0.0
    assert not [text for text in notation(game, position) if "*" in text]


# 帥 의 이웃 세 칸이 모두 2단 탑이라 움직일 수 없다.
STUCK = """\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2 ▽兵/▲兵 ▽槍/▲槍   .       .       .       .       .
 1  ▲帥   ▽兵/▲兵    .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 30
"""


def test_a_side_that_can_drop_has_not_lost() -> None:
    position = GAME.parse(STUCK.replace("▲- ▽-", "▲馬 ▽-"))
    assert GAME.outcome(position) is None
    # 맨 앞줄은 帥 의 1행이다.
    assert set(notation(GAME, position)) == {f"馬*{column}1" for column in "cdefg"}


def test_a_side_that_can_neither_move_nor_drop_has_lost() -> None:
    position = GAME.parse(STUCK)
    assert GAME.end_reason(position) is EndReason.NO_LEGAL_MOVES
    assert GAME.outcome(position) is Outcome.SECOND_WINS
    assert GAME.board_outcome(position) is Outcome.SECOND_WINS


def test_a_hand_with_nowhere_to_drop_does_not_save_a_side() -> None:
    # 帥 의 1행이 모두 막혀 놓을 칸도 없다.
    text = STUCK.replace(
        " 1  ▲帥   ▽兵/▲兵    .       .       .       .       .",
        " 1  ▲帥   ▽兵/▲兵   ▽兵     ▽兵     ▽兵     ▽兵     ▽兵",
    ).replace("▲- ▽-", "▲馬 ▽-")
    position = GAME.parse(text)
    assert GAME.end_reason(position) is EndReason.NO_LEGAL_MOVES


def test_the_three_hundredth_move_is_a_draw() -> None:
    text = INITIAL.replace("차례: ▲   ply: 0", "차례: ▽   ply: 299")
    before = GAME.parse(text)
    assert GAME.outcome(before) is None
    for move in ("a6-a5", "小*b6"):
        after = play(GAME, before, move)
        assert GAME.end_reason(after) is EndReason.MOVE_LIMIT
        assert GAME.legal_moves(after) == ()


# --- 신경망 입력 (ADR-0013) ----------------------------------------------------------------------


def test_the_planes_come_in_the_agreed_order() -> None:
    position = GAME.parse("""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .      ▽大
 4   .       .    ▲小/▽馬    .       .       .       .
 3   .       .       .       .       .       .       .
 2  ▲兵     ▲中     ▲侍     ▲忍      .       .       .
 1   .       .       .      ▲帥     ▲槍      .       .
손패: ▲槍馬 ▽小
차례: ▲   ply: 150
""")
    tensor = GAME.encode(position)
    assert GAME.tensor_shape == tensor.shape == (44, 7, 7)
    # 평면 = (나 0 / 상대 1) * 18 + 말(帥 大 槍 兵 中 侍 忍 小 馬) * 2 + (단 - 1).
    ones = {(int(p), int(r), int(c)) for p, r, c in np.argwhere(tensor[:36] == 1)}
    assert ones == {
        (0, 0, 3),
        (4, 0, 4),
        (6, 1, 0),
        (8, 1, 1),
        (10, 1, 2),
        (12, 1, 3),
        (15, 3, 2),
        (18, 6, 3),
        (20, 4, 6),
        (34, 3, 2),
    }
    assert tensor[:36].sum() == len(ones)
    # 손패는 (나, 상대) x (小 槍 馬).
    hands = [float(plane[0, 0]) for plane in tensor[36:42]]
    assert hands == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert all(np.all(plane == plane[0, 0]) for plane in tensor[36:])
    assert tensor[42, 0, 0] == 0.0
    assert tensor[43, 0, 0] == 0.5


def test_the_second_player_sees_the_same_position_the_same_way() -> None:
    first = GAME.parse("""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .      ▽馬      .
 4   .       .       .       .       .       .       .
 3   .      ▲侍      .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小馬 ▽槍
차례: ▲   ply: 20
""")
    # 판을 돌리고 색과 손패를 바꾼 같은 국면이다.
    second = GAME.parse("""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .      ▽侍      .
 4   .       .       .       .       .       .       .
 3   .      ▲馬      .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲槍 ▽小馬
차례: ▽   ply: 20
""")
    assert GAME.canonical(second) == GAME.canonical(first)
    np.testing.assert_array_equal(GAME.encode(second), GAME.encode(first))
    carried = {
        GAME.to_canonical_action_index(second, GAME.action_index(move))
        for move in GAME.legal_moves(second)
    }
    assert carried == {GAME.action_index(move) for move in GAME.legal_moves(first)}


# --- 변형 설정 -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "broken",
    [
        {"hand": (PieceType.MARSHAL,)},
        {
            "hand": (PieceType.RIDER, PieceType.MAJOR_GENERAL, PieceType.RIDER)
        },  # 같은 종류가 떨어져 있다
        {"kinds": MINI_GUNGI.kinds},  # 배치의 말이 목록에 없다
        {"kinds": (*MIDDLE_GUNGI.kinds, PieceType.MARSHAL)},
    ],
)
def test_a_broken_hand_or_piece_list_is_refused(broken: dict) -> None:
    with pytest.raises(ValueError):
        replace(MIDDLE_GUNGI, **broken)


def test_a_hand_only_kind_must_be_listed() -> None:
    with pytest.raises(ValueError):
        VariantConfig(
            width=3,
            height=4,
            max_tier=2,
            setup=(Placement(PieceType.MARSHAL, 1, 0),),
            move_limit=10,
            repetition_limit=3,
            hand=(PieceType.RIDER,),
        )


# --- 나노와 미니는 그대로다 -----------------------------------------------------------------------


def walk_fingerprint(config: VariantConfig) -> str:
    """무작위 대국 20판의 판 표기, 신경망 입력, 합법수(순서와 번호), 결과를 요약한 값."""
    game = Gungi(config)
    digest = hashlib.sha256()
    for seed in range(20):
        rng = random.Random(seed)
        position = game.initial_position()
        while True:
            digest.update(game.render(position).encode())
            digest.update(game.encode(position).tobytes())
            moves = game.legal_moves(position)
            for move in moves:
                digest.update(game.render_move(move).encode())
                index = game.action_index(move)
                digest.update(index.to_bytes(4, "big"))
                carried = game.to_canonical_action_index(position, index)
                digest.update(carried.to_bytes(4, "big"))
            if not moves:
                break
            position = game.apply_move(position, moves[rng.randrange(len(moves))])
        digest.update(str(game.outcome(position)).encode())
    return digest.hexdigest()


@pytest.mark.parametrize(
    ("config", "fingerprint"),
    [
        (NANO_GUNGI, "b20e6c3b70225524041615f36b022a71426dea3abe269ba4fcb5c88ee51fb404"),
        (MINI_GUNGI, "68d245b908e8843874c30be0c78d7f209d1e0e4e6aeb5930fe772bce2fb4a313"),
    ],
    ids=["nano", "mini"],
)
def test_the_variants_without_hands_are_unchanged(config: VariantConfig, fingerprint: str) -> None:
    """손패를 넣기 전의 코드(7e3d44c)로 만든 값이다."""
    assert walk_fingerprint(config) == fingerprint


@pytest.mark.parametrize("config", [NANO_GUNGI, MINI_GUNGI], ids=["nano", "mini"])
def test_the_key_and_the_pickle_of_a_variant_without_hands_are_unchanged(
    config: VariantConfig,
) -> None:
    """저장한 풀이와 시험 판이 이 모양의 키와 pickle 을 쓴다."""
    game = Gungi(config)
    position = game.initial_position().engine_position
    assert position.board_key == (position.board, position.side)
    assert position.__reduce__()[1] == (((position.board, position.side, 0),),)


@pytest.mark.parametrize("seed", range(30))
def test_a_random_episode_ends(seed: int) -> None:
    episode = play_random_episode(GAME, seed)
    assert len(episode.moves) <= MIDDLE_GUNGI.move_limit
