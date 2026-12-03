"""체크포인트: 세대 이름, 폴더 나열, 구조를 가중치에서 읽기."""

from pathlib import Path

import pytest
import torch

from ai.checkpoint import (
    checkpoint_path,
    generation_files,
    generation_of,
    has_checkpoints,
    load_network,
    save_network,
)
from ai.network import AuxiliaryHeads
from ai.resnet import POLICY_HEADS, ResNet, ResNetConfig
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import Gungi
from scripts.shared.setups import SETUPS

GAME = SETUPS["nano-gungi"].game


def network(config: ResNetConfig) -> ResNet:
    return ResNet(GAME.tensor_shape, GAME.action_space_size, config)


def test_a_generation_round_trips_through_its_file_name(tmp_path: Path) -> None:
    path = checkpoint_path(tmp_path, 42)

    assert path.name == "generation-0042.pt"
    assert generation_of(path) == 42


@pytest.mark.parametrize("name", ["generation-.pt", "generation-0042.pth", "best-0042.pt", "a.pt"])
def test_other_file_names_have_no_generation(name: str) -> None:
    assert generation_of(Path(name)) is None


def test_a_folder_lists_its_generations_in_order(tmp_path: Path) -> None:
    saved = network(ResNetConfig(1, 4))
    for generation in (10, 2, 1):
        save_network(saved, tmp_path, generation)
    (tmp_path / "generation-notes.pt").touch()

    assert list(generation_files(tmp_path)) == [1, 2, 10]
    assert has_checkpoints(tmp_path)


def test_an_empty_folder_has_no_generations(tmp_path: Path) -> None:
    assert not has_checkpoints(tmp_path)
    with pytest.raises(ValueError, match="체크포인트가 없다"):
        generation_files(tmp_path)


@pytest.mark.parametrize(("blocks", "channels"), [(1, 4), (3, 8)])
def test_a_checkpoint_of_another_size_is_read_from_its_weights(
    blocks: int, channels: int, tmp_path: Path
) -> None:
    saved = network(ResNetConfig(blocks, channels))
    path = save_network(saved, tmp_path, 1)

    loaded = load_network(GAME, path)

    assert loaded.config == ResNetConfig(blocks, channels)
    for name, weights in saved.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], weights)


@pytest.mark.parametrize(
    "heads",
    [
        AuxiliaryHeads(),
        AuxiliaryHeads(soft_policy=True),
        AuxiliaryHeads(opponent_policy=True),
        AuxiliaryHeads(short_values=1),
        AuxiliaryHeads(soft_policy=True, opponent_policy=True, short_values=2),
    ],
    ids=str,
)
def test_the_auxiliary_heads_are_read_from_the_weights(
    heads: AuxiliaryHeads, tmp_path: Path
) -> None:
    saved = ResNet(GAME.tensor_shape, GAME.action_space_size, ResNetConfig(3, 8), heads).eval()
    path = save_network(saved, tmp_path, 1)

    loaded = load_network(GAME, path).eval()

    assert (loaded.config, loaded.auxiliary) == (ResNetConfig(3, 8), heads)
    boards = torch.randn(2, *GAME.tensor_shape)
    outputs = loaded(boards)
    # 대국과 채점이 받는 것은 (정책, 가치) 둘뿐이다.
    assert len(outputs) == 2
    for one, other in zip(outputs, saved(boards), strict=True):
        assert torch.equal(one, other)


@pytest.mark.parametrize("heads", [AuxiliaryHeads(), AuxiliaryHeads(True, True, 2)], ids=str)
@pytest.mark.parametrize("head", POLICY_HEADS)
def test_the_shape_of_the_policy_output_is_read_from_the_weights(
    head: str, heads: AuxiliaryHeads, tmp_path: Path
) -> None:
    game = Gungi(MIDDLE_GUNGI)
    config = ResNetConfig(2, 8, policy_head=head)
    saved = ResNet(game.tensor_shape, game.action_space_size, config, heads).eval()
    path = save_network(saved, tmp_path, 1)

    loaded = load_network(game, path).eval()

    assert (loaded.config, loaded.auxiliary) == (config, heads)
    boards = torch.randn(2, *game.tensor_shape)
    for one, other in zip(loaded(boards), saved(boards), strict=True):
        assert torch.equal(one, other)


# 나눈 정책 출력을 넣기 전의 가중치 이름. 나노·미니의 예전 체크포인트가 이 이름을 쓴다.
OLD_NAMES = {
    "policy_head.0.0.weight",
    "policy_head.3.weight",
    "policy_head.3.bias",
    "soft_policy_head.3.weight",
    "opponent_policy_head.3.weight",
    "value_head.3.weight",
    "body.0.0.weight",
    "body.2.first.0.weight",
}


def test_the_old_weight_names_are_kept() -> None:
    heads = AuxiliaryHeads(True, True, 2)
    saved = ResNet(GAME.tensor_shape, GAME.action_space_size, ResNetConfig(1, 4), heads)

    assert set(saved.state_dict()) >= OLD_NAMES
    assert not any(name.startswith("policy_head.output") for name in saved.state_dict())
