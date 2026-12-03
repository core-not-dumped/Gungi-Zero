"""ResNet. 모양(값의 범위 포함)과 시드 재현성을 본다 — 성능 테스트는 두지 않는다."""

from dataclasses import replace
from typing import Any

import pytest
import torch

from ai.network import AuxiliaryHeads, Network
from ai.resnet import POLICY_HEADS, SPLIT_POLICY_HEADS, ResNet, ResNetConfig
from games.base import Game
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import Gungi, GungiDrop, GungiMove, PieceType
from games.nano_gungi import NANO_GUNGI
from games.tictactoe import TicTacToe

SMALL = ResNetConfig(blocks=2, channels=8)


@pytest.mark.parametrize(
    ("game", "tensor_shape", "actions"),
    [(TicTacToe(), (2, 3, 3), 9), (Gungi(NANO_GUNGI), (18, 4, 3), 288)],
    ids=["tictactoe", "nano-gungi"],
)
def test_the_resnet_follows_the_network_protocol(
    game: Game, tensor_shape: tuple[int, int, int], actions: int
) -> None:
    assert (game.tensor_shape, game.action_space_size) == (tensor_shape, actions)
    network: Network = ResNet(game.tensor_shape, game.action_space_size, SMALL).eval()
    # 가치가 범위를 벗어나는지 보려고 큰 값을 섞는다.
    boards = torch.randn(5, *tensor_shape) * 100

    logits, values = network(boards)

    assert logits.shape == (5, actions)
    assert values.shape == (5,)
    assert values.abs().max() <= 1


def build(seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    return ResNet((2, 3, 3), 9, SMALL).state_dict()


def test_the_same_seed_builds_the_same_weights() -> None:
    first, second, other = build(0), build(0), build(1)

    assert all(torch.equal(first[name], second[name]) for name in first)
    assert not all(torch.equal(first[name], other[name]) for name in first)


@pytest.mark.parametrize("config", [(0, 8), (1, 0)])
def test_an_empty_structure_is_rejected(config: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        ResNetConfig(*config)


ALL_HEADS = AuxiliaryHeads(soft_policy=True, opponent_policy=True, short_values=2)


def test_the_auxiliary_heads_leave_the_play_outputs_and_the_first_weights_alone() -> None:
    torch.manual_seed(0)
    network = ResNet((2, 3, 3), 9, SMALL, ALL_HEADS).eval()
    boards = torch.randn(5, 2, 3, 3)

    played = network(boards)
    learned = network.training_outputs(boards)

    assert len(played) == 2
    assert torch.equal(played[0], learned.policy)
    assert torch.equal(played[1], learned.value)
    assert learned.soft_policy is not None and learned.soft_policy.shape == (5, 9)
    assert learned.opponent_policy is not None and learned.opponent_policy.shape == (5, 9)
    assert learned.short_values is not None and learned.short_values.shape == (5, 2)
    assert learned.short_values.abs().max() <= 1
    # 보조 머리는 원래 머리 뒤에 만들어 원래 부분의 처음 가중치가 같다.
    plain, with_heads = build(0), network.state_dict()
    assert all(torch.equal(plain[name], with_heads[name]) for name in plain)
    assert len(with_heads) > len(plain)


def test_a_network_without_the_heads_computes_only_the_policy_and_the_value() -> None:
    learned = ResNet((2, 3, 3), 9, SMALL).training_outputs(torch.randn(2, 2, 3, 3))

    assert learned[2:] == (None, None, None)


# --- 나눈 정책 출력 (ADR-0013) -------------------------------------------------------------------

MIDDLE = Gungi(MIDDLE_GUNGI)


def split(head: str, heads: AuxiliaryHeads | None = None) -> ResNet:
    config = replace(SMALL, policy_head=head)
    return ResNet(MIDDLE.tensor_shape, MIDDLE.action_space_size, config, heads).eval()


@pytest.mark.parametrize("head", POLICY_HEADS)
def test_every_head_shape_covers_the_middle_action_space(head: str) -> None:
    logits, values = split(head)(torch.randn(3, *MIDDLE.tensor_shape))

    assert logits.shape == (3, 4949)
    assert values.shape == (3,)


def features_lit_at(square: int) -> torch.Tensor:
    """`square` 칸에서만 1 인 몸통의 출력."""
    features = torch.zeros(1, SMALL.channels, 7, 7)
    column, row = MIDDLE.geometry.column_and_row(square)
    features[0, :, row, column] = 1.0
    return features


@pytest.mark.parametrize("square", [0, 10, 48])
def test_the_planes_head_puts_the_move_and_the_drop_at_their_action_indices(square: int) -> None:
    """출발 칸의 특징은 그 칸에서 떠나는 옮기기만, 도착 칸의 특징은 그 칸에 놓는 수만 바꾼다."""
    head: Any = split("planes").policy_head
    lit = head.output(features_lit_at(square))
    blank = head.output(torch.zeros(1, SMALL.channels, 7, 7))
    changed = {int(index) for index in torch.nonzero((lit - blank)[0]).flatten()}

    expected = {
        MIDDLE.action_index(GungiMove(square, target, stack))
        for target in range(49)
        for stack in (False, True)
    } | {
        MIDDLE.action_index(GungiDrop(kind, square))
        for kind in (PieceType.MAJOR_GENERAL, PieceType.LANCE, PieceType.RIDER)
    }
    assert changed == expected


def test_the_products_head_multiplies_the_source_and_the_target_features() -> None:
    """쌓기 여부마다 `출발 칸의 특징 · 도착 칸의 특징` 이고, 놓기는 도착 칸의 값이다."""
    head: Any = split("products").policy_head
    features = torch.randn(2, SMALL.channels, 7, 7)
    logits = head.output(features)

    sources = head.output.sources(features).reshape(2, 2, -1, 49)
    targets = head.output.targets(features).reshape(2, 2, -1, 49)
    drops = head.output.drops(features)
    for stack, source, target in [(0, 3, 40), (1, 48, 0), (0, 10, 10)]:
        index = MIDDLE.action_index(GungiMove(source, target, stack=bool(stack)))
        scale = sources.shape[2] ** 0.5
        product = (sources[:, stack, :, source] * targets[:, stack, :, target]).sum(dim=1) / scale
        torch.testing.assert_close(logits[:, index], product)
    for number, kind in enumerate(MIDDLE_GUNGI.hand_kinds):
        index = MIDDLE.action_index(GungiDrop(kind, 9))
        torch.testing.assert_close(logits[:, index], drops[:, number, 1, 2])


@pytest.mark.parametrize("head", SPLIT_POLICY_HEADS)
def test_the_auxiliary_policies_use_the_split_output_too(head: str) -> None:
    network = split(head, ALL_HEADS)

    learned = network.training_outputs(torch.randn(2, *MIDDLE.tensor_shape))

    assert learned.soft_policy is not None and learned.soft_policy.shape == (2, 4949)
    assert learned.opponent_policy is not None and learned.opponent_policy.shape == (2, 4949)


@pytest.mark.parametrize("head", SPLIT_POLICY_HEADS)
def test_a_game_without_drops_can_use_the_split_output(head: str) -> None:
    game = Gungi(NANO_GUNGI)
    config = replace(SMALL, policy_head=head)

    logits, _ = ResNet(game.tensor_shape, game.action_space_size, config).eval()(
        torch.randn(2, *game.tensor_shape)
    )

    assert logits.shape == (2, 288)


@pytest.mark.parametrize("head", SPLIT_POLICY_HEADS)
def test_a_game_without_moves_between_squares_is_refused(head: str) -> None:
    game = TicTacToe()
    with pytest.raises(ValueError, match="행동 공간"):
        ResNet(game.tensor_shape, game.action_space_size, replace(SMALL, policy_head=head))


def test_an_unknown_head_shape_is_refused() -> None:
    with pytest.raises(ValueError, match="정책 출력"):
        replace(SMALL, policy_head="unknown")
