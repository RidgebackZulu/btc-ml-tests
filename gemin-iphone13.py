import numpy as np
from stl import mesh

def create_iphone_13_case_stl(filename="iphone_13_case.stl"):
    # --- iPhone 13 Dimensions (approximate, in mm) ---
    phone_width = 71.5
    phone_height = 146.7
    phone_depth = 7.65 # Thickness of the phone

    # --- Case Design Parameters (in mm) ---
    case_thickness = 1.8       # General wall thickness for TPU
    tolerance = 0.0            # Set to 0 for a perfect match of interior dimensions to phone dimensions.
    lip_height_over_screen = 1.2 # How much the lip rises above the screen surface
    lip_width = 1.8            # Width of the lip material around the screen edge (can be same as case_thickness)

    # --- Camera Cutout (iPhone 13 - simplified single rectangle) ---
    # The bump is roughly square and offset.
    cam_cutout_width = 30.0
    cam_cutout_height = 30.0
    # Position from TOP-LEFT of the PHONE's BACK
    cam_cutout_offset_x_from_left = 6.5 # Distance from phone's left edge to cutout's left edge
    cam_cutout_offset_y_from_top = 8.0 # Distance from phone's top edge to cutout's top edge

    # --- Charging Port Cutout (Bottom center) ---
    port_width = 10.0
    port_height = 6.0 # Generous height for various cables
    port_bottom_clearance = 1.0 # Clearance from the absolute bottom of the case, to ensure port hole is within the wall

    # --- Button Cutouts (Simplified - these are placeholders, real cutouts are more complex) ---
    # For simplicity, these are just conceptual. Adding them precisely makes the script much longer.
    # We'll make solid walls for now, but indicate where they'd be.
    # power_button_cutout_y_offset_from_top, power_button_cutout_height, power_button_cutout_depth
    # volume_buttons_cutout_y_offset_from_top, volume_buttons_cutout_height, volume_buttons_cutout_depth
    # mute_switch_cutout_y_offset_from_top, mute_switch_cutout_height, mute_switch_cutout_depth

    # --- Calculated Dimensions ---
    # Cavity for the phone
    cavity_width = phone_width + 2 * tolerance # With tolerance = 0, cavity_width = phone_width
    cavity_height = phone_height + 2 * tolerance # With tolerance = 0, cavity_height = phone_height
    cavity_depth = phone_depth # Phone sits on the back plate of the case

    # Outer dimensions of the case
    outer_width = cavity_width + 2 * case_thickness
    outer_height = cavity_height + 2 * case_thickness
    # Total depth: back_thickness + phone_cavity_depth + lip_over_screen
    # The back of the case is at z=0. Phone cavity starts at z=case_thickness.
    # Screen surface is at z = case_thickness + cavity_depth
    # Top of lip is at z = case_thickness + cavity_depth + lip_height_over_screen

    all_faces = []

    # Helper function to create faces for a cuboid given 8 vertices
    # Order: bottom-left-rear, bottom-right-rear, bottom-right-front, bottom-left-front,
    #        top-left-rear, top-right-rear, top-right-front, top-left-front
    def create_cuboid_faces(v0, v1, v2, v3, v4, v5, v6, v7):
        return [
            [v0, v1, v2], [v0, v2, v3],  # Bottom face
            [v4, v7, v6], [v4, v6, v5],  # Top face
            [v0, v3, v7], [v0, v7, v4],  # Left face
            [v1, v5, v6], [v1, v6, v2],  # Right face
            [v0, v4, v5], [v0, v5, v1],  # Rear face
            [v3, v2, v6], [v3, v6, v7]   # Front face
        ]

    # --- Define layers of vertices (X, Y, Z) ---
    # Origin (0,0,0) is at the external rear-bottom-left corner of the case.

    # Layer 0: External back surface (Z = 0)
    L0_v0 = np.array([0, 0, 0])
    L0_v1 = np.array([outer_width, 0, 0])
    L0_v2 = np.array([outer_width, outer_height, 0])
    L0_v3 = np.array([0, outer_height, 0])

    # Layer 1: Internal back surface / Phone cavity start (Z = case_thickness)
    L1_v0 = np.array([case_thickness, case_thickness, case_thickness])
    L1_v1 = np.array([outer_width - case_thickness, case_thickness, case_thickness])
    L1_v2 = np.array([outer_width - case_thickness, outer_height - case_thickness, case_thickness])
    L1_v3 = np.array([case_thickness, outer_height - case_thickness, case_thickness])

    # Layer 2: Phone screen surface / Lip base (Z = case_thickness + cavity_depth)
    z_L2 = case_thickness + cavity_depth
    L2_v0 = np.array([case_thickness, case_thickness, z_L2])
    L2_v1 = np.array([outer_width - case_thickness, case_thickness, z_L2])
    L2_v2 = np.array([outer_width - case_thickness, outer_height - case_thickness, z_L2])
    L2_v3 = np.array([case_thickness, outer_height - case_thickness, z_L2])

    # Layer 3: Top of the lip (Z = case_thickness + cavity_depth + lip_height_over_screen)
    z_L3 = case_thickness + cavity_depth + lip_height_over_screen
    L3_v0 = np.array([case_thickness - lip_width, case_thickness - lip_width, z_L3]) # Lip extends inwards
    L3_v1 = np.array([outer_width - case_thickness + lip_width, case_thickness - lip_width, z_L3])
    L3_v2 = np.array([outer_width - case_thickness + lip_width, outer_height - case_thickness + lip_width, z_L3])
    L3_v3 = np.array([case_thickness - lip_width, outer_height - case_thickness + lip_width, z_L3])
    
    # More precise lip vertices using outer dimensions for lip's outer boundary
    # Lip Outer Boundary (at Z_L2 and Z_L3) - these are the inner edges of the main case walls at screen height
    LipOuter_L2_v0 = L2_v0 
    LipOuter_L2_v1 = L2_v1
    LipOuter_L2_v2 = L2_v2
    LipOuter_L2_v3 = L2_v3

    LipOuter_L3_v0 = np.array([LipOuter_L2_v0[0], LipOuter_L2_v0[1], z_L3])
    LipOuter_L3_v1 = np.array([LipOuter_L2_v1[0], LipOuter_L2_v1[1], z_L3])
    LipOuter_L3_v2 = np.array([LipOuter_L2_v2[0], LipOuter_L2_v2[1], z_L3])
    LipOuter_L3_v3 = np.array([LipOuter_L2_v3[0], LipOuter_L2_v3[1], z_L3])

    # Lip Inner Boundary (at Z_L2 and Z_L3) - these define the actual screen opening
    LipInner_L2_v0 = np.array([case_thickness + lip_width, case_thickness + lip_width, z_L2])
    LipInner_L2_v1 = np.array([outer_width - case_thickness - lip_width, case_thickness + lip_width, z_L2])
    LipInner_L2_v2 = np.array([outer_width - case_thickness - lip_width, outer_height - case_thickness - lip_width, z_L2])
    LipInner_L2_v3 = np.array([case_thickness + lip_width, outer_height - case_thickness - lip_width, z_L2])
    
    LipInner_L3_v0 = np.array([LipInner_L2_v0[0], LipInner_L2_v0[1], z_L3])
    LipInner_L3_v1 = np.array([LipInner_L2_v1[0], LipInner_L2_v1[1], z_L3])
    LipInner_L3_v2 = np.array([LipInner_L2_v2[0], LipInner_L2_v2[1], z_L3])
    LipInner_L3_v3 = np.array([LipInner_L2_v3[0], LipInner_L2_v3[1], z_L3])


    # --- Build Faces ---

    # 1. Outer Bottom Surface (excluding port cutout area)
    # This needs to be built around the port cutout.
    # Port cutout centered on X, at bottom Y edge, on Z=0 plane (outer bottom)
    port_x_start = (outer_width - port_width) / 2
    port_x_end = port_x_start + port_width
    # Port is on the -Y edge, so its Y coordinates are 0 to case_thickness (for the wall)
    # For the hole on the bottom surface (Z=0):
    # Define vertices for the bottom plate segments around the port
    pb1 = L0_v0 
    pb2 = np.array([port_x_start, 0, 0])
    pb3 = np.array([port_x_end, 0, 0])
    pb4 = L0_v1 
    pb5 = np.array([0, case_thickness, 0]) # Inner edge of bottom wall
    pb6 = np.array([port_x_start, case_thickness, 0])
    pb7 = np.array([port_x_end, case_thickness, 0])
    pb8 = np.array([outer_width, case_thickness, 0])

    # Outer bottom surface (Z=0)
    # Left of port
    all_faces.extend([[pb1, pb2, pb6], [pb1, pb6, pb5]])
    # Right of port
    all_faces.extend([[pb3, pb4, pb8], [pb3, pb8, pb7]])
    # Behind port (if port doesn't go through full case_thickness in Y)
    # For simplicity, assume port hole is just on the Z=0 face and Y=0 face.

    # 2. Outer Side Walls (Vertical surfaces from Z=0 to Z=z_L2)
    # Left Outer Wall
    all_faces.extend([[L0_v0, L0_v3, L2_v3], [L0_v0, L2_v3, L2_v0]])
    # Right Outer Wall
    all_faces.extend([[L0_v1, L2_v1, L2_v2], [L0_v1, L2_v2, L0_v2]])
    # Rear Outer Wall (Y=0, from Z=0 to Z=z_L2) - This is tricky with port
    # For now, a solid rear outer wall, port will be a hole later
    all_faces.extend([[L0_v0, L2_v0, L2_v1], [L0_v0, L2_v1, L0_v1]])
    # Front Outer Wall (Y=outer_height, from Z=0 to Z=z_L2)
    all_faces.extend([[L0_v3, L0_v2, L2_v2], [L0_v3, L2_v2, L2_v3]])


    # 3. Inner Cavity Walls (Vertical: Z from case_thickness to z_L2)
    # Inner Left Wall
    all_faces.extend([[L1_v0, L2_v0, L2_v3], [L1_v0, L2_v3, L1_v3]])
    # Inner Right Wall
    all_faces.extend([[L1_v1, L1_v2, L2_v2], [L1_v1, L2_v2, L2_v1]])
    # Inner Rear Wall (Phone Back)
    all_faces.extend([[L1_v0, L1_v1, L1_v2], [L1_v0, L1_v2, L1_v3]]) # This is the surface phone rests on
    # Inner Front Wall (Sides of screen cavity) - these are lip inner surfaces
    # No, this is covered by Lip construction.

    # 4. Top Surface of Main Walls (Horizontal, at Z=case_thickness, between outer and inner)
    # This forms the "floor" of the phone cavity.
    # These faces define the surface connecting the outer wall (at Z=0) to the inner cavity wall start (at Z=case_thickness)
    # This is essentially the top surface of the bottom part of the case, before the cavity begins.
    # It should connect L0 (outer bottom edge points) to L1 (inner cavity bottom edge points)
    # The current implementation seems to connect L0 to L1, but the description "Top Surface of Main Walls"
    # and "floor of the phone cavity" can be confusing.
    # The actual floor the phone rests on is defined in section 3 as "Inner Rear Wall (Phone Back)".
    # Section 4 defines the horizontal surfaces that form the thickness of the case walls at the Z=case_thickness level.

    # Let's re-verify the vertices for section 4.
    # Bottom strip (Y min edge of the case, X from 0 to outer_width, Y from 0 to case_thickness, Z from 0 to case_thickness)
    # L0_v0 = (0,0,0), L0_v1 = (outer_width,0,0)
    # L1_v0 = (case_thickness, case_thickness, case_thickness), L1_v1 = (outer_width-case_thickness, case_thickness, case_thickness)
    # This creates the surface between (0,0,0)-(outer_width,0,0) and (case_thickness,case_thickness,case_thickness)-(outer_width-case_thickness,case_thickness,case_thickness)
    # This is not quite right. It should be the top surface of the solid part of the case walls.
    # The surface should be at Z=case_thickness, forming a frame.
    
    # Corrected logic for section 4: Surface at Z=case_thickness forming the frame around the cavity base.
    # Outer perimeter at Z=case_thickness:
    # Op_0 = (0, 0, case_thickness)
    # Op_1 = (outer_width, 0, case_thickness)
    # Op_2 = (outer_width, outer_height, case_thickness)
    # Op_3 = (0, outer_height, case_thickness)
    # Inner perimeter is L1_v0, L1_v1, L1_v2, L1_v3 already at Z=case_thickness.
    
    # So, the faces connect Op_n to L1_n:
    # Bottom strip (between Op_0, Op_1 and L1_v0, L1_v1)
    all_faces.extend([[np.array([0,0,case_thickness]), L1_v0, L1_v1], [np.array([0,0,case_thickness]), L1_v1, np.array([outer_width,0,case_thickness])]]) # Y-min strip
    # Top strip (between Op_3, Op_2 and L1_v3, L1_v2)
    all_faces.extend([[np.array([0,outer_height,case_thickness]), np.array([outer_width,outer_height,case_thickness]), L1_v2], [np.array([0,outer_height,case_thickness]), L1_v2, L1_v3]]) # Y-max strip
    # Left strip (between Op_0, Op_3 and L1_v0, L1_v3)
    all_faces.extend([[np.array([0,0,case_thickness]), np.array([0,outer_height,case_thickness]), L1_v3], [np.array([0,0,case_thickness]), L1_v3, L1_v0]]) # X-min strip
    # Right strip (between Op_1, Op_2 and L1_v1, L1_v2)
    all_faces.extend([[np.array([outer_width,0,case_thickness]), L1_v1, L1_v2], [np.array([outer_width,0,case_thickness]), L1_v2, np.array([outer_width,outer_height,case_thickness])]]) # X-max strip

    
    # 5. Lip Construction
    # Lip Top Surface (Horizontal, at Z=z_L3)
    all_faces.extend([[LipOuter_L3_v0, LipOuter_L3_v1, LipInner_L3_v1], [LipOuter_L3_v0, LipInner_L3_v1, LipInner_L3_v0]]) # Bottom
    all_faces.extend([[LipOuter_L3_v3, LipInner_L3_v3, LipInner_L3_v2], [LipOuter_L3_v3, LipInner_L3_v2, LipOuter_L3_v2]]) # Top
    all_faces.extend([[LipOuter_L3_v0, LipInner_L3_v0, LipInner_L3_v3], [LipOuter_L3_v0, LipInner_L3_v3, LipOuter_L3_v3]]) # Left
    all_faces.extend([[LipOuter_L3_v1, LipOuter_L3_v2, LipInner_L3_v2], [LipOuter_L3_v1, LipInner_L3_v2, LipInner_L3_v1]]) # Right

    # Lip Outer Vertical Surface (Connects top of main wall at z_L2 to top of lip at z_L3)
    all_faces.extend([[LipOuter_L2_v0, LipOuter_L3_v0, LipOuter_L3_v1], [LipOuter_L2_v0, LipOuter_L3_v1, LipOuter_L2_v1]]) # Bottom
    all_faces.extend([[LipOuter_L2_v3, LipOuter_L2_v2, LipOuter_L3_v2], [LipOuter_L2_v3, LipOuter_L3_v2, LipOuter_L3_v3]]) # Top
    all_faces.extend([[LipOuter_L2_v0, LipOuter_L2_v3, LipOuter_L3_v3], [LipOuter_L2_v0, LipOuter_L3_v3, LipOuter_L3_v0]]) # Left
    all_faces.extend([[LipOuter_L2_v1, LipOuter_L3_v1, LipOuter_L3_v2], [LipOuter_L2_v1, LipOuter_L3_v2, LipOuter_L2_v2]]) # Right
    
    # Lip Inner Vertical Surface (Screen opening edge, connects z_L2 to z_L3)
    all_faces.extend([[LipInner_L2_v0, LipInner_L3_v1, LipInner_L3_v0], [LipInner_L2_v0, LipInner_L2_v1, LipInner_L3_v1]]) # Bottom
    all_faces.extend([[LipInner_L2_v3, LipInner_L3_v2, LipInner_L3_v3], [LipInner_L2_v3, LipInner_L2_v2, LipInner_L3_v2]]) # Top
    all_faces.extend([[LipInner_L2_v0, LipInner_L3_v3, LipInner_L3_v0], [LipInner_L2_v0, LipInner_L2_v3, LipInner_L3_v3]]) # Left
    all_faces.extend([[LipInner_L2_v1, LipInner_L3_v2, LipInner_L3_v1], [LipInner_L2_v1, LipInner_L2_v2, LipInner_L3_v2]]) # Right

    # --- Camera Cutout ---
    # On the back surface (Z=0 to Z=case_thickness)
    # Position relative to internal cavity corner. Since cavity starts at (case_thickness, case_thickness)
    # from the case origin, the offsets are added to this.
    cam_abs_x_start = case_thickness + cam_cutout_offset_x_from_left
    cam_abs_x_end = cam_abs_x_start + cam_cutout_width
    
    # Y is height. Outer_height - case_thickness is the Y coordinate of the top inner edge of the cavity.
    # From this top inner edge, we offset downwards by cam_cutout_offset_y_from_top.
    cam_abs_y_end = (outer_height - case_thickness) - cam_cutout_offset_y_from_top # Top edge of cutout
    cam_abs_y_start = cam_abs_y_end - cam_cutout_height # Bottom edge of cutout

    # Define vertices for the camera hole
    # Outer surface (Z=0)
    CV_O_0 = np.array([cam_abs_x_start, cam_abs_y_start, 0])
    CV_O_1 = np.array([cam_abs_x_end, cam_abs_y_start, 0])
    CV_O_2 = np.array([cam_abs_x_end, cam_abs_y_end, 0])
    CV_O_3 = np.array([cam_abs_x_start, cam_abs_y_end, 0])
    # Inner surface (Z=case_thickness)
    CV_I_0 = np.array([cam_abs_x_start, cam_abs_y_start, case_thickness])
    CV_I_1 = np.array([cam_abs_x_end, cam_abs_y_start, case_thickness])
    CV_I_2 = np.array([cam_abs_x_end, cam_abs_y_end, case_thickness])
    CV_I_3 = np.array([cam_abs_x_start, cam_abs_y_end, case_thickness])

    # Create faces for the camera hole walls
    all_faces.extend([[CV_O_0, CV_I_1, CV_I_0], [CV_O_0, CV_O_1, CV_I_1]]) # Bottom wall of hole
    all_faces.extend([[CV_O_1, CV_I_2, CV_I_1], [CV_O_1, CV_O_2, CV_I_2]]) # Right wall of hole
    all_faces.extend([[CV_O_2, CV_I_3, CV_I_2], [CV_O_2, CV_O_3, CV_I_3]]) # Top wall of hole
    all_faces.extend([[CV_O_3, CV_I_0, CV_I_3], [CV_O_3, CV_O_0, CV_I_0]]) # Left wall of hole
    # Note: This creates an indent. To make it a through hole, the inner back plate (part of section 3)
    # would need to be constructed *around* CV_I_0 to CV_I_3, rather than being a solid rectangle.
    # For this simplified script, the "Inner Rear Wall" will cover the inside of this indent.

    # --- Charging Port Cutout ---
    # On the bottom wall of the case (Y=0 to Y=case_thickness for the wall itself)
    # The hole is on the external face (Y=0) and goes inwards up to Y=case_thickness.
    # The Z coordinates define the height of the port hole on that bottom face.
    # port_bottom_clearance is from the Z=0 plane upwards.
    
    port_z_start = port_bottom_clearance
    port_z_end = port_z_start + port_height

    # Vertices for the port hole on the outer surface of the bottom wall (Y=0)
    PV_O_0 = np.array([port_x_start, 0, port_z_start]) # Bottom-left-rear of hole
    PV_O_1 = np.array([port_x_end, 0, port_z_start])   # Bottom-right-rear of hole
    PV_O_2 = np.array([port_x_end, 0, port_z_end])     # Top-right-rear of hole
    PV_O_3 = np.array([port_x_start, 0, port_z_end])   # Top-left-rear of hole

    # Vertices for the port hole on the inner surface of the bottom wall (Y=case_thickness)
    PV_I_0 = np.array([port_x_start, case_thickness, port_z_start]) # Bottom-left-front of hole
    PV_I_1 = np.array([port_x_end, case_thickness, port_z_start])   # Bottom-right-front of hole
    PV_I_2 = np.array([port_x_end, case_thickness, port_z_end])     # Top-right-front of hole
    PV_I_3 = np.array([port_x_start, case_thickness, port_z_end])   # Top-left-front of hole
    
    # Create faces for port hole walls
    all_faces.extend([[PV_O_0, PV_I_0, PV_I_1], [PV_O_0, PV_I_1, PV_O_1]]) # Bottom surface of hole (floor of the hole at Z=port_z_start)
    all_faces.extend([[PV_O_1, PV_I_1, PV_I_2], [PV_O_1, PV_I_2, PV_O_2]]) # Right wall of hole (side at X=port_x_end)
    all_faces.extend([[PV_O_2, PV_I_2, PV_I_3], [PV_O_2, PV_I_3, PV_O_3]]) # Top surface of hole (ceiling of the hole at Z=port_z_end)
    all_faces.extend([[PV_O_3, PV_I_3, PV_I_0], [PV_O_3, PV_I_0, PV_O_0]]) # Left wall of hole (side at X=port_x_start)
    
    # The opening of the hole on the Y=0 face (external) is defined by PV_O_0, PV_O_1, PV_O_2, PV_O_3
    # The opening of the hole on the Y=case_thickness face (internal, into cavity) is PV_I_0, PV_I_1, PV_I_2, PV_I_3
    # The outer bottom surface (Section 1) was built to leave a gap for PV_O_0 to PV_O_1.
    # The port hole's "front" opening (into the cavity)
    all_faces.extend([[PV_I_0, PV_I_3, PV_I_2], [PV_I_0, PV_I_2, PV_I_1]])


    # --- Create the mesh ---
    if not all_faces:
        print("Warning: No faces were created. STL will be empty.")
        return

    faces_np = np.array(all_faces)
    case_mesh = mesh.Mesh(np.zeros(faces_np.shape[0], dtype=mesh.Mesh.dtype))
    case_mesh.vectors = faces_np

    # --- Save the STL file ---
    case_mesh.save(filename)
    print(f"Saved simplified iPhone 13 case to {filename}")
    print("REMINDER: This is a VERY simplified case. Test print and adjust dimensions.")
    print("Proper cutouts for buttons and refined camera area require CAD software or more complex scripting.")
    print(f"Tolerance is currently set to {tolerance} mm.")

if __name__ == '__main__':
    create_iphone_13_case_stl()
