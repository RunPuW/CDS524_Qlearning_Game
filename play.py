"""Play the Chrome Dino game — human keyboard or trained AI agent.

Provides pygame rendering layer on top of the pure-logic DinoGameEnv.
Supports recording gameplay to GIF for presentation.

Usage:
    python play.py human                                # Play manually
    python play.py ai --model checkpoints/best_model.pth  # Watch AI play
    python play.py ai --model best.pth --record demo.gif   # Record GIF
    python play.py ai --model best.pth --double --dueling  # With arch flags

Controls (human mode):
    SPACE / UP    — Jump
    DOWN          — Duck
    R             — Restart after game over
    ESC / Q       — Quit
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    logger.warning("pygame not installed -- rendering unavailable")

from config import GameConfig, TrainConfig
from environment import DinoGameEnv, Action

# -- Visual constants ---------------------------------------------------------

SCALE = 2.6  # Pixel scale factor
BG_COLOR = (247, 247, 247)
GROUND_COLOR = (83, 83, 83)
DINO_COLOR = (83, 83, 83)
DINO_DUCK_COLOR = (83, 83, 83)
CACTUS_COLOR = (87, 122, 58)
BIRD_COLOR = (178, 102, 54)
TEXT_COLOR = (220, 220, 220)  # Light text for dark dungeon background
HITBOX_COLOR = (255, 0, 0, 80)

FPS = 30

# -- Sprite paths (relative to project root) ----------------------------------

SPRITE_DIR = Path("image")
SPRITE_FILES = {
    "run1":          SPRITE_DIR / "Warriors-Run-1.png",
    "run2":          SPRITE_DIR / "Warriors-Run-2.png",
    "jump":          SPRITE_DIR / "Warrior-Leap.png",
    "duck":          SPRITE_DIR / "Warrior-Squat.png",
    "bird":          SPRITE_DIR / "bird.png",
    "monster_big":   SPRITE_DIR / "monster-big.png",
    "monster_small":  SPRITE_DIR / "monster-small.png",
    "background":    SPRITE_DIR / "background.png",
}


def remove_gray_background(surface: "pygame.Surface") -> "pygame.Surface":
    """Remove the gray checkerboard background baked into sprite PNGs.

    The AI-generated sprites have a gray checkerboard pattern (alternating
    ~59 and ~97 brightness gray pixels) instead of true alpha transparency.
    This function detects those pixels and makes them transparent.

    Returns a new RGBA surface with the gray background removed.
    """
    arr = pygame.surfarray.pixels3d(surface).copy()  # (W, H, 3)
    # NOTE: pygame surfarray is (width, height, channels) — transposed from PIL

    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)

    # Color range (max channel - min channel) — gray pixels have very low range
    color_range = np.max(arr, axis=2).astype(np.int16) - np.min(arr, axis=2).astype(np.int16)
    brightness = (r + g + b) / 3.0

    # Gray background: low color variation AND not too bright (exclude white)
    is_bg = (color_range < 25) & (brightness < 115)

    # Create RGBA surface
    w, h = surface.get_size()
    rgba_surface = pygame.Surface((w, h), pygame.SRCALPHA)
    alpha_arr = np.full((w, h), 255, dtype=np.uint8)
    alpha_arr[is_bg] = 0

    # Build RGBA array
    pixels_alpha = pygame.surfarray.pixels_alpha(rgba_surface)
    pixels_rgb = pygame.surfarray.pixels3d(rgba_surface)
    pixels_rgb[:] = arr
    pixels_alpha[:] = alpha_arr

    del pixels_alpha, pixels_rgb  # release surface locks
    return rgba_surface


def load_and_scale_sprite(
    path: Path,
    target_w: int,
    target_h: int,
    remove_bg: bool = True,
) -> "pygame.Surface":
    """Load a sprite PNG, optionally remove gray background, and scale.

    Args:
        path: Path to the PNG file.
        target_w: Target width in pixels (after game scale).
        target_h: Target height in pixels (after game scale).
        remove_bg: If True, remove the gray checkerboard background.

    Returns:
        A pygame Surface ready for blitting.
    """
    raw = pygame.image.load(str(path)).convert_alpha()
    if remove_bg:
        raw = remove_gray_background(raw)
    scaled = pygame.transform.smoothscale(raw, (target_w, target_h))
    return scaled


class GameRenderer:
    """Pygame renderer for the Chrome Dino game.

    Draws the game state from DinoGameEnv onto a pygame surface.
    Optionally captures frames for GIF recording.
    """

    def __init__(
        self,
        game_cfg: GameConfig,
        scale: int = SCALE,
        show_hitboxes: bool = False,
        record: bool = False,
    ) -> None:
        if not PYGAME_AVAILABLE:
            raise RuntimeError("pygame is required for rendering")

        self.cfg = game_cfg
        self.scale = scale
        self.show_hitboxes = show_hitboxes
        self.record = record

        self.width = game_cfg.screen_width * scale
        self.height = (game_cfg.screen_height + 40) * scale
        self.ground_y = game_cfg.ground_y * scale

        pygame.init()
        pygame.display.set_caption("Dungeon Runner -- RL Agent")
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", int(16 * scale // 2))
        self.small_font = pygame.font.SysFont("monospace", int(10 * scale // 2))

        self.frames: list[np.ndarray] = [] if record else []

        # -- Load sprites -----------------------------------------------------
        self._load_sprites()

        # -- Animation state --------------------------------------------------
        self.frame_counter = 0  # for run animation cycling

        # -- Parallax scrolling -----------------------------------------------
        self.bg_scroll = 0.0

    def _load_sprites(self) -> None:
        """Load and scale all sprite images."""
        s = self.scale

        # Warrior (dino replacement) — normal stance
        DINO_VIS = 1.3  # visual scale multiplier (display only)
        self.dino_vis = DINO_VIS
        dino_w = int(self.cfg.dino_width * s * DINO_VIS)
        dino_h = int(self.cfg.dino_height * s * DINO_VIS)

        # Duck dimensions (wider, shorter)
        duck_w = int(self.cfg.dino_width * 1.3 * s * DINO_VIS)
        duck_h = int(self.cfg.dino_duck_height * s * DINO_VIS)

        self.sprites_loaded = True
        try:
            self.spr_run1 = load_and_scale_sprite(
                SPRITE_FILES["run1"], dino_w, dino_h)
            self.spr_run2 = load_and_scale_sprite(
                SPRITE_FILES["run2"], dino_w, dino_h)
            self.spr_jump = load_and_scale_sprite(
                SPRITE_FILES["jump"], dino_w, dino_h)
            self.spr_duck = load_and_scale_sprite(
                SPRITE_FILES["duck"], duck_w, duck_h)

            self.spr_bird = load_and_scale_sprite(
                SPRITE_FILES["bird"], 1, 1)  # placeholder; resized per-obstacle

            self.spr_monster_big = load_and_scale_sprite(
                SPRITE_FILES["monster_big"], 1, 1)
            self.spr_monster_small = load_and_scale_sprite(
                SPRITE_FILES["monster_small"], 1, 1)

            # Store original aspect ratios (width / height) for proportional scaling
            from PIL import Image as PILImage
            self._aspect_ratios: dict[str, float] = {}
            for key, path in [
                ("bird", SPRITE_FILES["bird"]),
                ("cactus_large", SPRITE_FILES["monster_big"]),
                ("cactus_small", SPRITE_FILES["monster_small"]),
            ]:
                pil_img = PILImage.open(str(path))
                self._aspect_ratios[key] = pil_img.width / pil_img.height

            # Pre-cache bird and monster at common sizes (will resize on demand)
            self._obstacle_cache: dict[tuple[str, int, int], pygame.Surface] = {}

            # Background — no gray removal, this IS the background
            bg_raw = pygame.image.load(
                str(SPRITE_FILES["background"])).convert()
            self.bg_image = pygame.transform.smoothscale(
                bg_raw, (self.width, self.height))

            logger.info("[PASS] All sprites loaded successfully")
        except Exception as e:
            logger.warning("[WARN] Failed to load sprites: %s — falling back to rectangles", e)
            self.sprites_loaded = False

    def _get_obstacle_sprite(
        self, obs_type: str, w: int, h: int
    ) -> "pygame.Surface":
        """Get a scaled obstacle sprite, with caching."""
        key = (obs_type, w, h)
        if key not in self._obstacle_cache:
            if obs_type == "bird":
                base = self.spr_bird
            elif obs_type == "cactus_large":
                base = self.spr_monster_big
            else:  # cactus_small or default
                base = self.spr_monster_small

            # Scale the original (not the 1x1 placeholder) from file
            if obs_type == "bird":
                raw = pygame.image.load(
                    str(SPRITE_FILES["bird"])).convert_alpha()
            elif obs_type == "cactus_large":
                raw = pygame.image.load(
                    str(SPRITE_FILES["monster_big"])).convert_alpha()
            else:
                raw = pygame.image.load(
                    str(SPRITE_FILES["monster_small"])).convert_alpha()

            raw = remove_gray_background(raw)
            self._obstacle_cache[key] = pygame.transform.smoothscale(raw, (w, h))

        return self._obstacle_cache[key]

    def render(self, env: DinoGameEnv, info: dict[str, Any] | None = None) -> None:
        """Draw the current game state."""
        raw = env.get_raw_state()

        if self.sprites_loaded:
            self._render_sprites(raw, info)
        else:
            self._render_fallback(raw, info)

        pygame.display.flip()

        # Capture frame for recording
        if self.record:
            frame = pygame.surfarray.array3d(self.screen)
            frame = np.transpose(frame, (1, 0, 2))  # pygame uses (w,h,c)
            self.frames.append(frame)

    def _render_sprites(self, raw: dict, info: dict | None) -> None:
        """Render using sprite images with parallax background."""
        s = self.scale

        # -- Parallax background (scroll at 30% of game speed) ---------------
        self.bg_scroll += raw["game_speed"] * 0.3
        self.bg_scroll %= self.width

        scroll_x = int(self.bg_scroll)
        self.screen.blit(self.bg_image, (-scroll_x, 0))
        self.screen.blit(self.bg_image, (self.width - scroll_x, 0))

        # -- Ground line (visible on dark background) -------------------------
        ground_pixel_y = self.ground_y + self.cfg.dino_height * s
        # Draw a glowing ground line: outer glow + bright core
        pygame.draw.line(
            self.screen, (80, 60, 40),
            (0, ground_pixel_y + 2), (self.width, ground_pixel_y + 2), 4,
        )
        pygame.draw.line(
            self.screen, (180, 140, 80),
            (0, ground_pixel_y), (self.width, ground_pixel_y), 3,
        )

        # -- Warrior (dino) --------------------------------------------------
        dino_x = self.cfg.dino_x * s
        dino_y = raw["dino_y"] * s
        # Offset for visual enlargement: anchor feet to original hitbox bottom
        dv = self.dino_vis
        dino_hitbox_h = self.cfg.dino_height * s
        dino_vis_h = int(dino_hitbox_h * dv)
        dino_render_y = dino_y + dino_hitbox_h - dino_vis_h  # shift up

        if raw["is_jumping"]:
            img = self.spr_jump
            self.screen.blit(img, (dino_x, dino_render_y))
        elif raw["is_ducking"]:
            duck_hitbox_h = self.cfg.dino_duck_height * s
            duck_vis_h = int(duck_hitbox_h * dv)
            duck_bottom = dino_y + dino_hitbox_h  # original hitbox bottom
            duck_render_y = duck_bottom - duck_vis_h
            img = self.spr_duck
            self.screen.blit(img, (dino_x, duck_render_y))
        else:
            # Running animation: alternate every 8 frames
            self.frame_counter += 1
            if (self.frame_counter // 8) % 2 == 0:
                img = self.spr_run1
            else:
                img = self.spr_run2
            self.screen.blit(img, (dino_x, dino_render_y))

        # Hitbox overlay for dino (debug)
        if self.show_hitboxes:
            shrink = getattr(self.cfg, "dino_hitbox_shrink", 5) * s
            if raw["is_ducking"]:
                duck_top = dino_y + (self.cfg.dino_height - self.cfg.dino_duck_height) * s
                hb = pygame.Rect(
                    dino_x + shrink, duck_top + shrink,
                    int(self.cfg.dino_width * 1.3 * s) - 2 * shrink,
                    self.cfg.dino_duck_height * s - 2 * shrink,
                )
            else:
                hb = pygame.Rect(
                    dino_x + shrink, dino_y + shrink,
                    self.cfg.dino_width * s - 2 * shrink,
                    self.cfg.dino_height * s - 2 * shrink,
                )
            surf = pygame.Surface((hb.width, hb.height), pygame.SRCALPHA)
            surf.fill(HITBOX_COLOR)
            self.screen.blit(surf, hb.topleft)

        # -- Obstacles -------------------------------------------------------
        # Visual scale multiplier — sprites render bigger than hitbox
        VIS_SCALE = 1.8

        for obs_data in raw["obstacles"]:
            ox = int(obs_data["x"] * s)
            oy = int(obs_data["y"] * s)
            ow = int(obs_data["width"] * s)
            oh = int(obs_data["height"] * s)
            hitbox_bottom = oy + oh  # bottom edge of hitbox

            obs_type = obs_data["type"]

            # Target visual height
            vis_h = int(oh * VIS_SCALE)

            # Calculate width from original aspect ratio (no stretching)
            aspect = self._aspect_ratios.get(obs_type, 1.0)
            vis_w = int(vis_h * aspect)

            # Anchor sprite bottom to ground line (ground monsters)
            # Birds stay at their hitbox Y position (they fly)
            vis_ox = ox - (vis_w - ow) // 2   # center horizontally on hitbox
            if obs_type == "bird":
                vis_oy = oy - (vis_h - oh) // 2  # center vertically on hitbox
            else:
                vis_oy = ground_pixel_y - vis_h   # feet on ground

            obs_sprite = self._get_obstacle_sprite(obs_type, vis_w, vis_h)
            self.screen.blit(obs_sprite, (vis_ox, vis_oy))

            if self.show_hitboxes:
                shrink = self.cfg.obstacle_hitbox_shrink * s
                hb = pygame.Rect(
                    ox + shrink, oy + shrink,
                    ow - 2 * shrink, oh - 2 * shrink,
                )
                surf = pygame.Surface((hb.width, hb.height), pygame.SRCALPHA)
                surf.fill(HITBOX_COLOR)
                self.screen.blit(surf, hb.topleft)

        # -- HUD (Score / Speed) with dark backdrop for readability -----------
        hud_bg = pygame.Surface((210, 50), pygame.SRCALPHA)
        hud_bg.fill((0, 0, 0, 140))
        self.screen.blit(hud_bg, (self.width - 215, 5))

        score_text = self.font.render(
            f"Score: {raw['score']}", True, (255, 230, 150))
        speed_text = self.small_font.render(
            f"Speed: {raw['game_speed']:.1f}", True, (200, 200, 200))
        self.screen.blit(score_text, (self.width - 200, 10))
        self.screen.blit(speed_text, (self.width - 200, 35))

        # Agent info overlay
        if info:
            action_names = {0: "IDLE", 1: "JUMP", 2: "DUCK"}
            action_bg = pygame.Surface((150, 25), pygame.SRCALPHA)
            action_bg.fill((0, 0, 0, 140))
            self.screen.blit(action_bg, (5, 5))

            action_text = self.small_font.render(
                f"Action: {action_names.get(info.get('action', 0), '?')}",
                True, (200, 200, 200),
            )
            self.screen.blit(action_text, (10, 10))

    def _render_fallback(self, raw: dict, info: dict | None) -> None:
        """Fallback: render with colored rectangles (original behavior)."""
        self.screen.fill(BG_COLOR)

        # Ground line
        ground_pixel_y = self.ground_y + self.cfg.dino_height * self.scale
        pygame.draw.line(
            self.screen, GROUND_COLOR,
            (0, ground_pixel_y), (self.width, ground_pixel_y), 2,
        )

        # Dino
        dino_x = self.cfg.dino_x * self.scale
        dino_y = raw["dino_y"] * self.scale

        if raw["is_ducking"]:
            duck_h = self.cfg.dino_duck_height * self.scale
            duck_top = dino_y + (self.cfg.dino_height - self.cfg.dino_duck_height) * self.scale
            dino_rect = pygame.Rect(
                dino_x, duck_top,
                self.cfg.dino_width * self.scale * 1.3, duck_h,
            )
            pygame.draw.rect(self.screen, DINO_DUCK_COLOR, dino_rect)
            pygame.draw.circle(
                self.screen, BG_COLOR,
                (int(dino_x + self.cfg.dino_width * self.scale * 1.1),
                 int(duck_top + duck_h * 0.3)),
                max(2, self.scale),
            )
        else:
            dino_rect = pygame.Rect(
                dino_x, dino_y,
                self.cfg.dino_width * self.scale,
                self.cfg.dino_height * self.scale,
            )
            pygame.draw.rect(self.screen, DINO_COLOR, dino_rect)
            pygame.draw.circle(
                self.screen, BG_COLOR,
                (int(dino_x + self.cfg.dino_width * self.scale * 0.75),
                 int(dino_y + self.cfg.dino_height * self.scale * 0.2)),
                max(2, self.scale),
            )

        # Obstacles
        for obs_data in raw["obstacles"]:
            ox = obs_data["x"] * self.scale
            oy = obs_data["y"] * self.scale
            ow = obs_data["width"] * self.scale
            oh = obs_data["height"] * self.scale

            color = BIRD_COLOR if obs_data["type"] == "bird" else CACTUS_COLOR
            obs_rect = pygame.Rect(ox, oy, ow, oh)
            pygame.draw.rect(self.screen, color, obs_rect)

            if self.show_hitboxes:
                shrink = self.cfg.obstacle_hitbox_shrink * self.scale
                hb = pygame.Rect(ox + shrink, oy + shrink,
                                 ow - 2 * shrink, oh - 2 * shrink)
                surf = pygame.Surface((hb.width, hb.height), pygame.SRCALPHA)
                surf.fill(HITBOX_COLOR)
                self.screen.blit(surf, hb.topleft)

        # Score and speed HUD
        score_text = self.font.render(
            f"Score: {raw['score']}", True, (83, 83, 83))
        speed_text = self.small_font.render(
            f"Speed: {raw['game_speed']:.1f}", True, (83, 83, 83))
        self.screen.blit(score_text, (self.width - 200, 10))
        self.screen.blit(speed_text, (self.width - 200, 35))

        if info:
            action_names = {0: "IDLE", 1: "JUMP", 2: "DUCK"}
            action_text = self.small_font.render(
                f"Action: {action_names.get(info.get('action', 0), '?')}",
                True, (83, 83, 83),
            )
            self.screen.blit(action_text, (10, 10))

    def show_game_over(self, score: int) -> None:
        """Display game over overlay."""
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, 0))

        go_text = self.font.render("GAME OVER", True, (220, 50, 50))
        score_text = self.font.render(f"Score: {score}", True, (255, 255, 255))
        hint_text = self.small_font.render(
            "Press R to restart, ESC to quit", True, (200, 200, 200))

        self.screen.blit(
            go_text,
            (self.width // 2 - go_text.get_width() // 2, self.height // 3),
        )
        self.screen.blit(
            score_text,
            (self.width // 2 - score_text.get_width() // 2,
             self.height // 3 + 40),
        )
        self.screen.blit(
            hint_text,
            (self.width // 2 - hint_text.get_width() // 2,
             self.height // 3 + 80),
        )
        pygame.display.flip()

    def save_gif(self, path: str, fps: int = 15) -> None:
        """Save recorded frames as GIF.

        Requires the imageio package. Falls back to saving individual
        frames as PNG if imageio is not available.
        """
        if not self.frames:
            logger.warning("No frames recorded")
            return

        try:
            import imageio.v2 as imageio
            path_obj = Path(path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)

            # Subsample for reasonable file size
            step = max(1, len(self.frames) // 300)
            frames_to_save = self.frames[::step]

            imageio.mimsave(str(path), frames_to_save, fps=fps, loop=0)
            logger.info("Saved GIF (%d frames) to %s", len(frames_to_save), path)
        except ImportError:
            logger.warning("imageio not installed -- saving frames as PNG instead")
            frame_dir = Path(path).with_suffix("")
            frame_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(self.frames[::5]):
                from PIL import Image
                img = Image.fromarray(frame)
                img.save(frame_dir / f"frame_{i:04d}.png")

    def close(self) -> None:
        pygame.quit()


# -- Play modes ---------------------------------------------------------------

def play_human(game_cfg: GameConfig | None = None) -> None:
    """Play the game with keyboard controls."""
    cfg = game_cfg or GameConfig()
    env = DinoGameEnv(config=cfg, seed=int(time.time()) % 10000)
    renderer = GameRenderer(cfg, show_hitboxes=False)

    running = True
    while running:
        state = env.reset()
        done = False
        info: dict = {}

        while not done:
            renderer.clock.tick(FPS)

            # Handle input
            action = Action.DO_NOTHING
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    done = True
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                        done = True

            keys = pygame.key.get_pressed()
            if keys[pygame.K_SPACE] or keys[pygame.K_UP]:
                action = Action.JUMP
            elif keys[pygame.K_DOWN]:
                action = Action.DUCK

            if not done:
                state, _, done, info = env.step(action)
                renderer.render(env, info)

        if running:
            renderer.show_game_over(info.get("score", 0))

            # Wait for restart or quit
            waiting = True
            while waiting and running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        waiting = False
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_r:
                            waiting = False
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            running = False
                            waiting = False

    renderer.close()


def play_ai(
    model_path: str,
    train_cfg: TrainConfig | None = None,
    game_cfg: GameConfig | None = None,
    num_episodes: int = 5,
    record_path: str | None = None,
    slow: bool = False,
) -> None:
    """Watch a trained AI agent play.

    Args:
        model_path: Path to saved model checkpoint.
        train_cfg: Must match training architecture.
        game_cfg: Game configuration.
        num_episodes: Number of episodes to play.
        record_path: If set, save gameplay as GIF.
        slow: If True, run at reduced speed for easier viewing.
    """
    import torch
    from agent import DQNAgent

    cfg = train_cfg or TrainConfig()
    gcfg = game_cfg or GameConfig()

    env = DinoGameEnv(config=gcfg, seed=0)
    agent = DQNAgent(config=cfg)
    agent.load(model_path)
    agent.epsilon = 0.0

    renderer = GameRenderer(gcfg, record=record_path is not None)
    target_fps = 20 if slow else FPS

    for ep in range(num_episodes):
        state = env.reset()
        done = False
        info: dict = {}

        while not done:
            renderer.clock.tick(target_fps)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    renderer.close()
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        renderer.close()
                        return

            action = agent.select_action(state, training=False)
            state, _, done, info = env.step(action)
            renderer.render(env, info)

        score = info.get("score", 0)
        logger.info("Episode %d/%d -- Score: %d", ep + 1, num_episodes, score)

        renderer.show_game_over(score)
        time.sleep(1.5)

    if record_path:
        renderer.save_gif(record_path)

    renderer.close()


# -- CLI ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Play Chrome Dino")
    subparsers = parser.add_subparsers(dest="mode", help="Play mode")

    # Human mode
    sub_human = subparsers.add_parser("human", help="Play with keyboard")

    # AI mode
    sub_ai = subparsers.add_parser("ai", help="Watch trained agent play")
    sub_ai.add_argument("--model", "-m", type=str, required=True, help="Model path")
    sub_ai.add_argument("--episodes", "-n", type=int, default=5)
    sub_ai.add_argument("--record", type=str, default=None, help="GIF output path")
    sub_ai.add_argument("--double", action="store_true")
    sub_ai.add_argument("--dueling", action="store_true")
    sub_ai.add_argument("--per", action="store_true")
    sub_ai.add_argument("--slow", action="store_true", help="Slower playback")

    args = parser.parse_args()

    if not PYGAME_AVAILABLE:
        logger.error(
            "pygame is required for play mode. Install with: pip install pygame"
        )
        sys.exit(1)

    if args.mode == "human":
        play_human()
    elif args.mode == "ai":
        cfg = TrainConfig(
            use_double=args.double,
            use_dueling=args.dueling,
            use_per=args.per,
        )
        play_ai(
            model_path=args.model,
            train_cfg=cfg,
            num_episodes=args.episodes,
            record_path=args.record,
            slow=args.slow,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()