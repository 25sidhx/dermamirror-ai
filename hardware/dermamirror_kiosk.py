from build123d import *

# ==============================================================================
# DermaMirror AI — 15.6" Portrait Wall-Mounted Smart Mirror & Ring-Light Kiosk
# Units: mm | Parametric, Interference-Free, VESA 75x75 + Raspberry Pi 5 Mount
# ==============================================================================
MIRROR_W = 214.0
MIRROR_H = 340.0
WALL = 4.0
CORNER_R = 12.0

BEZEL_SIDE = 20.0
BEZEL_TOP = 84.0     # Dedicated studio crown housing concentric ring-light + camera
BEZEL_BOT = 24.0

OUTER_W = MIRROR_W + 2 * BEZEL_SIDE          # 254.0 mm
OUTER_H = MIRROR_H + BEZEL_TOP + BEZEL_BOT   # 448.0 mm
BEZEL_D = 12.0
REAR_D = 34.0

# Mirror aperture centered vertically with room for the top studio crown
MIRROR_CY = (BEZEL_BOT - BEZEL_TOP) / 2.0    # -30.0 mm
MIRROR_TOP_Y = MIRROR_CY + MIRROR_H / 2.0    # +140.0 mm

# Camera + LED Ring-Light Collar dead-center in the top studio crown
CAM_Y = MIRROR_TOP_Y + BEZEL_TOP / 2.0       # +182.0 mm (margin to top edge: 42 mm)
RING_OD = 72.0                                # R=36 mm -> fits cleanly inside ±42 mm top bezel!
RING_ID = 46.0                                # R=23 mm -> clear optical window around Ø24 mm bore
RING_PROTRUSION = 7.0
RING_CHANNEL_D = 4.5
DIFFUSER_T = 3.0
CAM_BORE_D = 24.0

boss_x = OUTER_W / 2.0 - 11.0
boss_y = OUTER_H / 2.0 - 11.0

# 1. REAR HOUSING (Shelled enclosure + VESA 75x75 pad + Pi 5 standoffs + vents + IO slot)
with BuildPart() as rear_bp:
    with BuildSketch(Plane.XY):
        RectangleRounded(OUTER_W, OUTER_H, CORNER_R)
    extrude(amount=REAR_D)

    # Hollow interior cavity leaving 4mm walls and 4mm rear backplate
    with BuildSketch(Plane.XY.offset(WALL)):
        RectangleRounded(OUTER_W - 2 * WALL, OUTER_H - 2 * WALL, CORNER_R - WALL)
    extrude(amount=REAR_D, mode=Mode.SUBTRACT)

    # Reinforced VESA 75x75 wall-mount pad on exterior rear face
    with BuildSketch(Plane.XY):
        RectangleRounded(96.0, 96.0, 8.0)
    extrude(amount=-3.0)

    # VESA 75x75 M4 mounting holes (through rear pad + backplate)
    with Locations(Plane.XY.offset(-3.0)):
        with GridLocations(75.0, 75.0, 2, 2):
            Hole(radius=2.25, depth=WALL + 4.0)

    # 4x Corner M4 assembly bosses inside the cavity
    with Locations(Plane.XY.offset(WALL)):
        with Locations(
            (-boss_x, -boss_y),
            (boss_x, -boss_y),
            (-boss_x, boss_y),
            (boss_x, boss_y),
        ):
            Cylinder(radius=6.0, height=REAR_D - WALL, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Hole(radius=1.7, depth=REAR_D - WALL - 2.0)

    # Raspberry Pi 5 standoffs (58 x 49 mm exact hole pattern, lower cavity)
    pi_cx, pi_cy = 0.0, -88.0
    with Locations(Plane.XY.offset(WALL)):
        with Locations(
            (pi_cx - 29.0, pi_cy - 24.5),
            (pi_cx + 29.0, pi_cy - 24.5),
            (pi_cx - 29.0, pi_cy + 24.5),
            (pi_cx + 29.0, pi_cy + 24.5),
        ):
            Cylinder(radius=3.8, height=7.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Hole(radius=1.35, depth=7.0)

    # Left & Right side thermal ventilation slots (6 vertical cooling slots per side)
    with BuildSketch(Plane.YZ.offset(OUTER_W / 2.0 + 1.0)):
        for i in range(6):
            with Locations(((-110.0 + i * 24.0), 18.0)):
                SlotOverall(width=14.0, height=4.0, rotation=90)
    extrude(amount=-(OUTER_W + 2.0), mode=Mode.SUBTRACT)

    # Bottom IO & USB-C PD power pass-through slot
    with BuildSketch(Plane.XZ.offset(OUTER_H / 2.0 + 1.0)):
        with Locations((0.0, 14.0)):
            SlotOverall(width=46.0, height=11.0)
    extrude(amount=14.0, mode=Mode.SUBTRACT)

rear_housing = rear_bp.part
rear_housing.label = "rear_housing"
rear_housing.color = Color(0.16, 0.15, 0.14)  # Matte espresso charcoal

# 2. FRONT BEZEL (Mirror recess + Concentric LED Ring-Light Collar + Optical Camera Bore)
with BuildPart() as bezel_bp:
    with BuildSketch(Plane.XY.offset(REAR_D)):
        RectangleRounded(OUTER_W, OUTER_H, CORNER_R)
    extrude(amount=BEZEL_D)

    # Rear display recess pocket (from Z = REAR_D up 8mm)
    with BuildSketch(Plane.XY.offset(REAR_D)):
        with Locations((0.0, MIRROR_CY)):
            RectangleRounded(MIRROR_W + 2.0, MIRROR_H + 2.0, 4.0)
    extrude(amount=8.0, mode=Mode.SUBTRACT)

    # Through viewing aperture for two-way mirror glass (6mm retention lip all around)
    with BuildSketch(Plane.XY.offset(REAR_D + 8.0)):
        with Locations((0.0, MIRROR_CY)):
            RectangleRounded(MIRROR_W - 12.0, MIRROR_H - 12.0, 3.0)
    extrude(amount=BEZEL_D, mode=Mode.SUBTRACT)

    # Concentric forward LED Ring-Light Collar fully seated on top studio crown
    ring_z = REAR_D + BEZEL_D
    with BuildSketch(Plane.XY.offset(ring_z)):
        with Locations((0.0, CAM_Y)):
            Circle(radius=RING_OD / 2.0)
            Circle(radius=RING_ID / 2.0, mode=Mode.SUBTRACT)
    extrude(amount=RING_PROTRUSION)

    # Annular channel cut into front of ring collar for LED strip + frosted diffuser
    with BuildSketch(Plane.XY.offset(ring_z + RING_PROTRUSION - RING_CHANNEL_D)):
        with Locations((0.0, CAM_Y)):
            Circle(radius=RING_OD / 2.0 - 2.5)
            Circle(radius=RING_ID / 2.0 + 2.5, mode=Mode.SUBTRACT)
    extrude(amount=RING_CHANNEL_D + 1.0, mode=Mode.SUBTRACT)

    # Optical camera bore centered through bezel
    with Locations(Plane.XY.offset(REAR_D)):
        with Locations((0.0, CAM_Y)):
            Cylinder(
                radius=CAM_BORE_D / 2.0,
                height=BEZEL_D + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    # 4x Corner M4 clearance holes matching rear housing bosses
    with Locations(Plane.XY.offset(REAR_D)):
        with Locations(
            (-boss_x, -boss_y),
            (boss_x, -boss_y),
            (-boss_x, boss_y),
            (boss_x, boss_y),
        ):
            Hole(radius=2.2, depth=BEZEL_D + 1.0)

front_bezel = bezel_bp.part
front_bezel.label = "front_bezel"
front_bezel.color = Color(0.95, 0.93, 0.89)  # Warm ivory bezel

# 3. FROSTED LED DIFFUSER RING (seated cleanly inside ring-light channel)
with BuildPart() as diffuser_bp:
    ring_z = REAR_D + BEZEL_D
    with BuildSketch(Plane.XY.offset(ring_z + RING_PROTRUSION - RING_CHANNEL_D)):
        with Locations((0.0, CAM_Y)):
            Circle(radius=RING_OD / 2.0 - 3.0)
            Circle(radius=RING_ID / 2.0 + 3.0, mode=Mode.SUBTRACT)
    extrude(amount=DIFFUSER_T)

led_diffuser = diffuser_bp.part
led_diffuser.label = "led_diffuser"
led_diffuser.color = Color(0.99, 0.98, 0.94)  # Frosted opal acrylic

# 4. CAMERA MODULE CARRIER BRACKET (mounted flush behind bezel, clear of outer walls!)
with BuildPart() as cam_bp:
    with BuildSketch(Plane.XY.offset(REAR_D - 4.0)):
        with Locations((0.0, CAM_Y)):
            RectangleRounded(38.0, 30.0, 4.0)
            Circle(radius=7.5, mode=Mode.SUBTRACT)
    extrude(amount=4.0)
    with Locations(Plane.XY.offset(REAR_D - 4.0)):
        with Locations(
            (-10.5, CAM_Y - 6.25),
            (10.5, CAM_Y - 6.25),
            (-10.5, CAM_Y + 6.25),
            (10.5, CAM_Y + 6.25),
        ):
            Hole(radius=1.1, depth=5.0)

camera_bracket = cam_bp.part
camera_bracket.label = "camera_bracket"
camera_bracket.color = Color(0.32, 0.44, 0.36)  # Anodized sage-green bracket

result = Compound(children=[rear_housing, front_bezel, led_diffuser, camera_bracket])
