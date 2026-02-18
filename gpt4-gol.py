import pygame
import numpy as np
import random

# Config
WIDTH, HEIGHT = 800, 800
CELL_SIZE = 10
GRID_WIDTH = WIDTH // CELL_SIZE
GRID_HEIGHT = HEIGHT // CELL_SIZE
FPS = 10

# Colors
BG_COLOR = (10, 10, 10)
GRID_COLOR = (40, 40, 40)
ALIVE_COLOR = (0, 255, 0)
BUTTON_COLOR = (50, 50, 255)
BUTTON_HOVER = (100, 100, 255)
TEXT_COLOR = (255, 255, 255)

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT + 50))
pygame.display.set_caption("Game of Life")
font = pygame.font.SysFont(None, 24)
clock = pygame.time.Clock()

# Grid
grid = np.zeros((GRID_HEIGHT, GRID_WIDTH), dtype=int)

# Patterns
patterns = {
    "block": [[1, 1], [1, 1]],
    "blinker": [[1, 1, 1]],
    "glider": [[0, 1, 0], [0, 0, 1], [1, 1, 1]],
    "toad": [[0, 1, 1, 1], [1, 1, 1, 0]],
    "beacon": [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
}

def add_pattern(grid, pattern, top, left):
    pat = np.array(pattern)
    h, w = pat.shape
    if top + h < GRID_HEIGHT and left + w < GRID_WIDTH:
        grid[top:top+h, left:left+w] |= pat

def randomly_seed_grid(grid, n=30):
    grid.fill(0)
    for _ in range(n):
        pattern = random.choice(list(patterns.values()))
        y = random.randint(0, GRID_HEIGHT - len(pattern))
        x = random.randint(0, GRID_WIDTH - len(pattern[0]))
        add_pattern(grid, pattern, y, x)

def draw_grid():
    for y in range(GRID_HEIGHT):
        for x in range(GRID_WIDTH):
            rect = pygame.Rect(x*CELL_SIZE, y*CELL_SIZE, CELL_SIZE, CELL_SIZE)
            color = ALIVE_COLOR if grid[y, x] == 1 else BG_COLOR
            pygame.draw.rect(screen, color, rect)
    for x in range(0, WIDTH, CELL_SIZE):
        pygame.draw.line(screen, GRID_COLOR, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, CELL_SIZE):
        pygame.draw.line(screen, GRID_COLOR, (0, y), (WIDTH, y))

def update_grid(grid):
    new_grid = np.copy(grid)
    for y in range(GRID_HEIGHT):
        for x in range(GRID_WIDTH):
            neighbors = np.sum(grid[max(0, y-1):min(y+2, GRID_HEIGHT),
                                    max(0, x-1):min(x+2, GRID_WIDTH)]) - grid[y, x]
            if grid[y, x] == 1 and (neighbors < 2 or neighbors > 3):
                new_grid[y, x] = 0
            elif grid[y, x] == 0 and neighbors == 3:
                new_grid[y, x] = 1
    return new_grid

def draw_button():
    button_rect = pygame.Rect(WIDTH // 2 - 50, HEIGHT + 10, 100, 30)
    mouse_pos = pygame.mouse.get_pos()
    hover = button_rect.collidepoint(mouse_pos)
    pygame.draw.rect(screen, BUTTON_HOVER if hover else BUTTON_COLOR, button_rect)
    text = font.render("Restart", True, TEXT_COLOR)
    screen.blit(text, (button_rect.x + 20, button_rect.y + 5))
    return button_rect

# Init with random patterns
randomly_seed_grid(grid)

running = True
simulating = False

while running:
    screen.fill(BG_COLOR)
    draw_grid()
    button_rect = draw_button()
    pygame.display.flip()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                simulating = not simulating
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if button_rect.collidepoint(event.pos):
                randomly_seed_grid(grid)
                simulating = False

    if simulating:
        grid = update_grid(grid)

    clock.tick(FPS)

pygame.quit()
