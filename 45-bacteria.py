import pygame
import random
import math
import time

# Initialize pygame
pygame.init()

# Main screen settings
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Bacteria Simulation")
font = pygame.font.SysFont(None, 20)
stats_font = pygame.font.SysFont(None, 20)

# Colors
BG_COLOR = (30, 30, 30)
TEXT_COLOR = (200, 200, 200)

# Bacteria class
class Bacteria:
    def __init__(self):
        self.x = random.randint(0, WIDTH)
        self.y = random.randint(0, HEIGHT)
        self.speed = random.uniform(0.5, 2)
        self.hunting = random.uniform(0, 1)
        self.fear = random.uniform(0, 1)
        self.hp = random.randint(50, 100)
        self.attack = random.randint(5, 20)
        self.exp = 0
        self.kills = 0
        self.replication_factor = 3
        self.mating_desire = random.uniform(0, 1)
        self.color = (255, 255, 255)
        self.mate_timer = None
        self.mode_timer = time.time()
        self.mode_duration = random.randint(5, 30)
        self.mode = random.choice(["hunting", "mating"])
        self.friends = set()
        self.parents = set()

    def switch_mode(self):
        current_time = time.time()
        if current_time - self.mode_timer > self.mode_duration:
            self.mode_timer = current_time
            self.mode_duration = random.randint(5, 30)
            self.mode = "mating" if self.mode == "hunting" else "hunting"

    def move(self, bacteria_list):
        self.switch_mode()

        foes = [b for b in bacteria_list if b is not self and b not in self.friends and b not in self.parents]
        potential_mates = [b for b in bacteria_list if b.mode == "mating" and b is not self and b not in self.parents]

        if self.mode == "mating" and potential_mates:
            mate = min(potential_mates, key=lambda b: math.hypot(b.x - self.x, b.y - self.y))
            dx, dy = mate.x - self.x, mate.y - self.y
            dist = math.hypot(dx, dy)
            if dist > 0:
                self.color = (255, 255, 0)  # Yellow for mating
                if dist < 5:
                    if self.mate_timer is None:
                        self.mate_timer = time.time()
                    elif time.time() - self.mate_timer >= 7:
                        self.replicate(bacteria_list, mate)
                        self.hp += 10
                        self.exp += 1
                        self.mate_timer = None
                else:
                    self.mate_timer = None
                self.x += self.speed * dx / dist
                self.y += self.speed * dy / dist
        elif self.mode == "hunting" and foes:
            target = random.choice(foes)
            dx, dy = target.x - self.x, target.y - self.y
            dist = math.hypot(dx, dy)
            if dist > 0:
                self.color = (255, 0, 0)  # Red for hunting
                self.x += self.speed * dx / dist
                self.y += self.speed * dy / dist
                if dist < 5:
                    target.hp -= self.attack
                    if target.hp <= 0:
                        bacteria_list.remove(target)
                        self.attack += 1
                        self.exp += 1
                        self.kills += 1
        else:
            self.color = (255, 255, 255)

        self.x = max(0, min(WIDTH, self.x))
        self.y = max(0, min(HEIGHT, self.y))

    def replicate(self, bacteria_list, mate):
        child = Bacteria()
        child.x, child.y = (self.x + mate.x) // 2, (self.y + mate.y) // 2
        child.speed = random.choice([self.speed, mate.speed])
        child.hunting = random.choice([self.hunting, mate.hunting])
        child.fear = random.choice([self.fear, mate.fear])
        child.hp = random.choice([self.hp, mate.hp])
        child.attack = random.choice([self.attack, mate.attack])
        child.mating_desire = random.choice([self.mating_desire, mate.mating_desire])
        child.parents = {self, mate}
        self.friends.add(child)
        mate.friends.add(child)
        self.friends.add(mate)
        mate.friends.add(self)
        bacteria_list.append(child)

    def draw(self):
        pygame.draw.circle(screen, self.color, (int(self.x), int(self.y)), 4)

# Create initial bacteria population
bacteria_list = [Bacteria() for _ in range(100)]

# Main loop
running = True
while running:
    screen.fill(BG_COLOR)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    mouse_x, mouse_y = pygame.mouse.get_pos()
    hovered_bacteria = None

    mating_count = sum(1 for b in bacteria_list if b.mode == "mating")
    hunting_count = sum(1 for b in bacteria_list if b.mode == "hunting")

    for bac in bacteria_list[:]:
        bac.move(bacteria_list)
        bac.draw()

        if math.hypot(mouse_x - bac.x, mouse_y - bac.y) < 5:
            hovered_bacteria = bac

    stats = [
        f"Total Bacteria: {len(bacteria_list)}",
        f"Mating Mode: {mating_count}",
        f"Hunting Mode: {hunting_count}"
    ]
    for i, stat in enumerate(stats):
        text_img = stats_font.render(stat, True, TEXT_COLOR)
        screen.blit(text_img, (10, 10 + i * 20))

    pygame.display.flip()
    pygame.time.wait(20)

pygame.quit()