
import pygame
import cv2
import numpy as np

# ---------- SETTINGS ----------
VIDEO = "1000105898.mp4"
COLS = 110
FONT_SIZE = 11

BG = (5, 5, 20)
INK = (240, 220, 205)

INTRO = 5.0
RAMP = " .:-=+*#%@"
HIDE_BLACKOUTS = True
# ------------------------------


def find_box(path):
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found: {path}")

    y0, x0 = 10**9, 10**9
    y1, x1 = 0, 0
    n = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        if n % 20 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ys, xs = np.where(gray > 12)

            if len(ys):
                y0 = min(y0, ys.min())
                y1 = max(y1, ys.max())
                x0 = min(x0, xs.min())
                x1 = max(x1, xs.max())

        n += 1

    cap.release()

    if y1 == 0 or x1 == 0:
        raise ValueError("Could not detect the eyes in the video.")

    return y0, y1 + 1, x0, x1 + 1


def load_frames(path):
    y0, y1, x0, x1 = find_box(path)

    rows = max(1, int(COLS * (y1-y0) / (x1-x0) * 0.5))

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    raw = []
    bright = []

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        gray = cv2.cvtColor(
            frame[y0:y1, x0:x1],
            cv2.COLOR_BGR2GRAY
        )

        bright.append(gray.mean())

        small = cv2.resize(
            gray,
            (COLS, rows),
            interpolation=cv2.INTER_AREA
        )

        raw.append(small.astype(np.float32))

    cap.release()

    if not raw:
        raise ValueError("No frames found in video.")

    dark = np.array(bright) < np.median(bright) * 0.4

    good = np.stack([
        r for r, d in zip(raw, dark) if not d
    ])

    lo, hi = np.percentile(good, 2), np.percentile(good, 98)

    frames = []
    last = None

    for gray, is_dark in zip(raw, dark):

        if HIDE_BLACKOUTS and is_dark and last is not None:
            frames.append(last)
            continue

        gray = np.clip(
            (gray-lo) / max(hi-lo, 1),
            0,
            1
        )

        last = (gray * (len(RAMP)-1)).astype(int).tolist()
        frames.append(last)

    return frames, fps, rows


def main():

    pygame.init()

    frames, fps, rows = load_frames(VIDEO)
    print("Video loaded! Creating ASCII window...")

    font = pygame.font.SysFont(
        "consolas",
        FONT_SIZE
    )

    cw, ch = font.size("M")[0], font.get_linesize()

    screen = pygame.display.set_mode(
        (COLS*cw, rows*ch)
    )
    print("ASCII window created!")

    pygame.display.set_caption("ASCII Eyes")

    glyphs = [
        font.render(char, True, INK)
        for char in RAMP
    ]

    appear = np.random.default_rng(7).random(
        (rows, COLS)
    ).tolist()

    clock = pygame.time.Clock()
    start = pygame.time.get_ticks()

    running = True

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        t = (pygame.time.get_ticks()-start)/1000

        reveal = min(1.0, t/INTRO)

        grid = frames[int(t*fps) % len(frames)]

        screen.fill(BG)

        for r in range(rows):
            for c in range(COLS):

                k = grid[r][c]

                if k and appear[r][c] <= reveal:

                    screen.blit(
                        glyphs[k],
                        (c*cw, r*ch)
                    )

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


if __name__ == "__main__":
    main()
