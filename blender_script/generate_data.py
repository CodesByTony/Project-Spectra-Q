# Import the necessary libraries
# random is for generating random numbers
# os is for working with file paths
import bpy
import random
import os

# --- CONFIGURATION ---
# These are the settings we can change

# IMPORTANT: Tell Blender where to save the images.
# We'll create a folder named 'output' inside the Blender script directory.
output_folder = 'output'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
OUTPUT_PATH = os.path.abspath(output_folder)


# IMPORTANT: Tell Blender where our 3D model is.
# we will need to change this path to where we saved our .stl file.
MODEL_PATH = "PATH_TO_YOUR_3D_MODEL.stl" 

# How many total images do we want to create?
# Half will be perfect, half will be defective.
TOTAL_IMAGES = 100 

# --- END OF CONFIGURATION ---


def setup_scene():
    """Clears the scene and sets up the camera and lighting."""
    # Delete all existing objects
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

    # Create a camera
    bpy.ops.object.camera_add(location=(0, -5, 2))
    camera = bpy.context.object
    bpy.context.scene.camera = camera
    
    # Point the camera at the center (where our object will be)
    camera.data.dof.focus_object = bpy.data.objects.get("Target")
    if not camera.data.dof.focus_object:
        bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
        bpy.context.object.name = "Target"
        camera.data.dof.focus_object = bpy.context.object

    # Create a light source
    bpy.ops.object.light_add(type='POINT', location=(3, -3, 3))
    light = bpy.context.object
    light.data.energy = 1000  # Adjust brightness


def randomize_transform(obj):
    """Applies small random rotations to an object."""
    obj.rotation_euler[0] += random.uniform(-0.2, 0.2) # Rotate around X-axis
    obj.rotation_euler[1] += random.uniform(-0.2, 0.2) # Rotate around Y-axis
    obj.rotation_euler[2] += random.uniform(-3.14, 3.14) # Rotate around Z-axis (full spin)


def create_defect(target_obj):
    """Creates a small cylinder to act as a scratch or dent."""
    bpy.ops.mesh.primitive_cylinder_add(
        radius=0.02, 
        depth=0.5, 
        location=(random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5), random.uniform(0.1, 0.5))
    )
    defect = bpy.context.object
    # Make it a different color (e.g., metallic and rough)
    mat = bpy.data.materials.new(name="DefectMaterial")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs['Metallic'].default_value = 0.8
    bsdf.inputs['Roughness'].default_value = 0.2
    defect.data.materials.append(mat)
    

# --- MAIN SCRIPT LOGIC ---

for i in range(TOTAL_IMAGES):
    
    # 1. Set up a clean scene
    setup_scene()
    
    # 2. Import our 3D model
    bpy.ops.import_mesh.stl(filepath=MODEL_PATH)
    model = bpy.context.object
    
    # 3. Apply random rotations to make each image unique
    randomize_transform(model)
    
    # 4. Decide if this image will be perfect or defective
    is_defective = (i % 2 == 1)
    
    if is_defective:
        # If it's defective, create the defect
        create_defect(model)
        folder_name = "defective"
    else:
        # If it's perfect, do nothing
        folder_name = "perfect"

    # 5. Set up the file path for saving
    image_name = f"{folder_name}_{i+1:04d}.png" # e.g., "defective_0001.png"
    file_path = os.path.join(OUTPUT_PATH, folder_name, image_name)
    
    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 6. Render and save the image
    bpy.context.scene.render.filepath = file_path
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.ops.render.render(write_still=True)
    
    print(f"Generated image {i+1}/{TOTAL_IMAGES}: {image_name}")

print("--- Data generation complete! ---")