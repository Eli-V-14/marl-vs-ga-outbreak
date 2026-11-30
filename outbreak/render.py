"""pygame drawing. The only module in outbreak/ that imports pygame; training code never imports it."""
import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from outbreak.maps import grid_to_rgb

HUMAN_COLOR = (66, 135, 245)
ZOMBIE_COLOR = (200, 40, 40)
TEXT_COLOR = (255, 255, 255)
SHOUT_COLOR = (255, 230, 90)


class Renderer:
    def __init__(self, world, scale=14):
        self.scale = scale
        map_h, map_w = world.grid.shape
        self.size = (map_w * scale, map_h * scale)
        pygame.init()
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption("Outbreak")
        self.font = pygame.font.SysFont("consolas", 16)
        self._map_surf = None
        self._map_grid = None

    def _map_surface(self, grid):
        # rebuild the background only when the map changes (new episode)
        if self._map_grid is not grid:
            surf = pygame.surfarray.make_surface(grid_to_rgb(grid).swapaxes(0, 1))
            self._map_surf = pygame.transform.scale(surf, self.size)
            self._map_grid = grid
        return self._map_surf

    def draw(self, world, status="", fog=True):
        self.screen.blit(self._map_surface(world.grid), (0, 0))
        visible = getattr(world, "hive_visible", None)
        if fog and visible is not None and visible.any():
            # darken what the hive can't see
            shade = pygame.Surface((visible.shape[1], visible.shape[0]), pygame.SRCALPHA)
            alpha = pygame.surfarray.pixels_alpha(shade)
            alpha[:] = (~visible).T * 110
            del alpha
            self.screen.blit(pygame.transform.scale(shade, self.size), (0, 0))
        for _, i, r in getattr(world, "shouts", ()):
            x, y = world.pos[int(i)]
            pygame.draw.circle(self.screen, SHOUT_COLOR, (int(x * self.scale), int(y * self.scale)),
                               int(r * self.scale), 1)
        radius = max(2, int(self.scale * 0.4))
        for (x, y), zombie in zip(world.pos, world.is_zombie):
            color = ZOMBIE_COLOR if zombie else HUMAN_COLOR
            pygame.draw.circle(self.screen, color, (int(x * self.scale), int(y * self.scale)), radius)

        hud = f"seed {world.seed}  t={world.t}  humans {world.n_humans_left}  zombies {int(world.is_zombie.sum())}"
        if status:
            hud += f"  [{status}]"
        self.screen.blit(self.font.render(hud, True, TEXT_COLOR, (0, 0, 0)), (6, 6))
        pygame.display.flip()

    def close(self):
        pygame.quit()