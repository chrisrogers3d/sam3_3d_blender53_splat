import re

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)

PALETTE = [(1.0, 0.6, 0.0), (0.0, 0.25, 1.0), (0.0, 0.8, 0.05), (1.0, 0.02, 0.02),
           (0.45, 0.0, 1.0), (0.0, 0.7, 0.9), (1.0, 0.2, 0.0), (1.0, 0.0, 0.4)]


LIGHTS_MAT = "SAM3 Scene Lights"
LIGHTS_ATTR = "sam3_color"
LIGHTS_NODE = "Scene Lights Amount"
LIGHTS_SURF = "sam3_surface"            # per splat: (roughness, metallic, unused)


def _lights_amount(self, context):
    mat = bpy.data.materials.get(LIGHTS_MAT)
    node = mat.node_tree.nodes.get(LIGHTS_NODE) if mat and mat.node_tree else None
    if node:
        node.outputs[0].default_value = self.lights_amount


def _redraw(self, context):
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()


def _overlay_dirty(self, context):
    from . import draw
    draw.invalidate()
    _redraw(self, context)


class SPLATSAM_StatLine(bpy.types.PropertyGroup):
    name: StringProperty()


class SPLATSAM_Point(bpy.types.PropertyGroup):
    co: FloatVectorProperty(name="Position", size=3, description="Object-local position")
    positive: BoolProperty(name="Positive", default=True)


def _text_to_name(self, context):
    """Text segments are named after their prompt, unless the user renamed them by hand."""
    new = self.text.strip()
    if not new:
        return
    if self.name == self.auto_name or re.fullmatch(r"part\d*", self.name):
        self.name = new
        self.auto_name = new


class SPLATSAM_Segment(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="part",
                         description="Name of the segment this prompt produces (used for the extracted object)")
    auto_name: StringProperty(options={"HIDDEN"}, description="Last name taken from the text prompt")
    mode: EnumProperty(name="Prompt", description="How the segment prompt is given", items=[
        ("POINTS", "Points", "Segment prompt by clicks: click points on the splat; they are projected "
                             "into every view where they are visible"),
        ("TEXT", "Text", "Segment prompt by text (SAM3 text grounding); comma-separate synonyms. "
                         "Clicks are optional helpers: a positive click adds what it hits, "
                         "a negative click removes it"),
    ], default="POINTS")
    text: StringProperty(name="Positive Text", default="", description="Text of this segment prompt; comma-separate synonyms",
                         update=_text_to_name)
    locked: BoolProperty(name="Keep Result", default=False,
                         description="Keep this segment as it is now. Segment Splat skips its prompt, and "
                                     "neither a new run nor Re-apply Cleanup changes its splats. Use it "
                                     "to solve other segment prompts without redoing this one")
    exclude: StringProperty(name="Negative Text", default="",
                            description="Text prompt(s), comma separated, for things that must NOT end up in "
                                        "this segment (e.g. leaves). Their masks are cut out of the "
                                        "segment's mask in every view")
    strays: BoolProperty(name="Include Strays", default=False,
                         description="After the cleanup, this segment also takes splats the views could "
                                     "not judge: faint splats (below Min Opacity) sitting among its own, "
                                     "and splats enclosed by it on all sides (e.g. inside a cab). Only "
                                     "adds splats. Press Re-apply Cleanup after changing it")
    color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0, max=1,
                               default=(1.0, 0.6, 0.0), update=_overlay_dirty,
                               description="Overlay color of the segment")
    points: CollectionProperty(type=SPLATSAM_Point)


class SPLATSAM_ObjectData(bpy.types.PropertyGroup):
    segments: CollectionProperty(type=SPLATSAM_Segment)
    index: IntProperty(default=0)


class SPLATSAM_Settings(bpy.types.PropertyGroup):
    server: StringProperty(name="ComfyUI Server", default="http://127.0.0.1:8188",
                           description="URL of the ComfyUI server that runs SAM3")
    backend: EnumProperty(name="SAM3 Nodes", default="NATIVE", items=[
        ("NATIVE", "Native", "ComfyUI's built-in SAM3 nodes (SAM3_Detect). No custom nodes needed"),
        ("CUSTOM", "ComfyUI-SAM3", "The ComfyUI-SAM3 custom nodes plus the Blender SAM3 bridge node")])
    native_model: StringProperty(name="Checkpoint", default="sam3.1_multiplex_fp16.safetensors",
                                 description="SAM3 checkpoint in ComfyUI/models/checkpoints")
    native_refine: IntProperty(name="Refine", default=2, min=0, max=5,
                               description="SAM decoder refinement passes of the native node")
    model_path: StringProperty(name="Model", default="models/sam3/sam3.pt")

    crop_mode: EnumProperty(name="Crop", items=[
        ("AUTO", "Auto", "Drop far floaters with a percentile bound"),
        ("BOX", "Box Object", "Only points inside a box object (Empty cube or mesh bounds)"),
        ("SELECTION", "Selection", "Only the points selected in edit mode"),
    ], default="AUTO")
    crop_percentile: FloatProperty(name="Percentile", default=1.0, min=0, max=20,
                                   description="Per-axis percentile trimmed before padding")
    box_object: PointerProperty(name="Box", type=bpy.types.Object)
    alpha_min: FloatProperty(name="Min Opacity", default=0.02, min=0, max=1)

    n_azimuth: IntProperty(name="Azimuths", default=8, min=2, max=24)
    arc: FloatProperty(name="Orbit Arc", default=360, min=20, max=360,
                       description="Spread views over this many degrees, centered on the viewport's "
                                   "direction (narrow it for captures shot from one side)")
    elev_low: FloatProperty(name="Low", default=10, min=-60, max=80, description="Low ring elevation (degrees)")
    elev_high: FloatProperty(name="High", default=40, min=-60, max=80, description="High ring elevation (degrees)")
    top_view: BoolProperty(name="Top", default=True)
    resolution: IntProperty(name="Resolution", default=1024, min=256, max=2048)
    splat_px: IntProperty(name="Min Splat px", default=1, min=1, max=7,
                          description="Smallest footprint in pixels; larger splats use their Gaussian scale")
    render_alpha: FloatProperty(name="Render Opacity", default=0.02, min=0, max=1,
                                description="Splats below this opacity are left out of the SAM renders "
                                            "(they still get labeled)")
    depth_tol: FloatProperty(name="Depth Tol", default=0.01, min=0.001, max=0.5,
                             description="Visibility tolerance, fraction of the crop size")

    confidence: FloatProperty(name="Text Confidence", default=0.2, min=0.01, max=1)
    min_frac: FloatProperty(name="Min Vote", default=0.2, min=0.01, max=1,
                            description="Fraction of a point's views that must agree")
    min_views: IntProperty(name="Min Views", default=3, min=1, max=32,
                           description="A point must be seen in at least this many prompted views to get a label")
    propagate: BoolProperty(name="Propagate", default=True,
                            description="Second pass: re-prompt views where no click was visible from points already labeled")
    others_negative: BoolProperty(name="Others as Negatives", default=True,
                                  description="Other point-segments' clicks act as negative points")
    zoom: BoolProperty(name="Zoom to Clicks", default=True,
                       description="Point segments with 3+ clicks render only the splats inside a padded "
                                   "box around the clicks, so the object fills the SAM image")
    grow_rounds: IntProperty(name="Re-runs", default=3, min=0, max=6,
                             description="How many times a segment may re-run with a bigger zoom box when "
                                         "its result presses against the box. 0 = never re-run")
    grow_touch: FloatProperty(name="Edge Share", default=0.02, min=0.001, max=0.5, subtype="FACTOR",
                              description="Re-run when more than this share of the segment's splats lie "
                                          "at a face of the zoom box. Higher = fewer re-runs")
    zoom_pad: FloatProperty(name="Zoom Pad", default=0.35, min=0.05, max=3,
                            description="Padding of the zoom box, as a fraction of the clicks' largest extent. "
                                        "The box grows by itself when the result presses against it")
    click_bound: BoolProperty(name="Bound by Clicks", default=True,
                              description="Point segments cannot hold splats outside their zoom box "
                                          "(or, without zoom, a padded box around 3+ clicks)")
    bound_pad: FloatProperty(name="Bound Pad", default=0.35, min=0.0, max=3,
                             description="Without Zoom to Clicks: padding of the bound, as a fraction of "
                                         "the clicks' largest extent")
    cleanup: BoolProperty(name="Spatial Cleanup", default=True,
                          description="After the vote: fill hidden splats from their neighbors, smooth "
                                      "speckle and drop stray islands (re-apply without re-running SAM)")
    voxel_ref: EnumProperty(name="Voxel Size From", default="SEGMENT", items=[
        ("SEGMENT", "Segment", "Each segment gets its own voxel size, from the size of its object and "
                               "its splat spacing. Independent of how much of the scene the crop covers"),
        ("CROP", "Crop", "One voxel size for all segments, a fraction of the crop size")])
    seg_voxel: FloatProperty(name="Voxel", default=0.025, min=0.002, max=0.2, precision=3,
                             description="Cleanup voxel size, fraction of the segment's object size. "
                                         "Kept between the sizes that hold 2 and 60 splats per voxel")
    inst_density: FloatProperty(name="Instance Density", default=4.0, min=1.5, max=100,
                                description="Instances are split on voxels holding this many splats on "
                                            "average, so the size follows the splat spacing. Lower "
                                            "separates touching objects but can break sparse parts")
    voxel_frac: FloatProperty(name="Voxel", default=0.01, min=0.001, max=0.1, precision=3,
                              description="Cleanup voxel size, fraction of the crop size")
    fill_iters: IntProperty(name="Fill Steps", default=2, min=0, max=10,
                            description="Voxel rings unseen splats are filled inwards from labeled ones")
    smooth: FloatProperty(name="Smooth", default=0.7, min=0, max=1,
                          description="Neighborhood share another class needs before a splat flips (0 = off)")
    min_island: FloatProperty(name="Min Island", default=0.05, min=0, max=1,
                              description="Text segments drop pieces smaller than this fraction of their "
                                          "largest piece. Point segments keep only the pieces with clicks")
    stray_enclose: FloatProperty(name="Enclosure", default=0.8, min=0.5, max=1.0, subtype="FACTOR",
                                 description="Include Strays: an unjudged splat joins the segment when "
                                             "the segment surrounds it in this share of directions. "
                                             "Lower takes more (open cabs, undersides), higher takes "
                                             "only fully enclosed splats")
    instances: BoolProperty(name="Split Instances", default=True,
                            description="Write sam3_instance: separate connected pieces per segment "
                                        "(e.g. each figure of a 'nutcracker' text segment)")
    instance_voxel: FloatProperty(name="Instance Voxel", default=0.005, min=0.001, max=0.05, precision=4,
                                  description="Voxel size for splitting instances, fraction of the crop "
                                              "size. Smaller separates touching objects but can break thin parts")
    workdir: StringProperty(name="Work Dir", subtype="DIR_PATH", default="",
                            description="Renders and masks (default: Blender temp)")

    focus_size: FloatProperty(name="Zoom Size", default=0.1, min=0.005, max=1, subtype="FACTOR",
                              description="Zoom to Click frames an area this big around the clicked splat, "
                                          "as a fraction of the splat's size. Smaller = closer in")

    show_prompts: BoolProperty(name="Prompts", default=True, update=_redraw)
    show_result: BoolProperty(name="Result Overlay", default=True, update=_overlay_dirty)
    show_hull: BoolProperty(name="Show Click Hull", default=False, update=_redraw,
                            description="Draw the convex hull of the active segment's positive clicks "
                                        "(needs 4 or more clicks). A view only: it does not change the "
                                        "segmentation. Select Inside picks the splats it contains")
    show_strays: BoolProperty(name="Show Strays", default=False, update=_overlay_dirty,
                              description="Result overlay: draw the splats added by Include Strays in "
                                          "white (faint) and magenta (enclosed)")
    overlay_size: FloatProperty(name="Size", default=2.0, min=1, max=8, update=_redraw)
    overlay_max: IntProperty(name="Max Points", default=400000, min=10000, max=4000000, update=_overlay_dirty)

    extract_which: EnumProperty(name="Segments", default="ACTIVE", items=[
        ("ACTIVE", "Active", "Only the segment selected in the list"),
        ("ALL", "All", "Every segment")])
    extract_split: EnumProperty(name="Split", default="WHOLE", items=[
        ("WHOLE", "Whole", "One object per segment"),
        ("INSTANCE", "Per Instance", "One object per separate piece of the segment (sam3_instance); "
                                     "small leftovers go to _rest")])
    extract_keep: BoolProperty(name="Keep in Original", default=False,
                               description="Copy the splats into the new objects and leave the original "
                                           "untouched. Off: the splats are moved out of the original")
    extract_locator: BoolProperty(name="Locator + Box", default=True,
                                  description="Parent each new object to an Empty at its opacity-weighted "
                                              "center, with a bounding box Empty")
    fill_margin: FloatProperty(name="Margin", default=0.25, min=0.0, soft_max=1.0, unit="LENGTH",
                               description="How far the repair reaches past the object's outline seen from above")
    fill_shadow: BoolProperty(name="Replace Shadow", default=True,
                              description="Grow the repair over dark ground next to the object (its baked shadow)")
    fill_shadow_level: FloatProperty(name="Shadow Level", default=0.7, min=0.3, max=0.95, subtype="FACTOR",
                                     description="Ground darker than this share of the surrounding brightness "
                                                 "counts as shadow. Higher replaces more ground")
    fill_recolor: FloatProperty(name="Match Brightness", default=0.85, min=0.0, max=1.0, subtype="FACTOR",
                                description="How strongly each copied patch is brightened or darkened to "
                                            "match the ground expected at its new place")
    lights_amount: FloatProperty(name="Amount", default=1.0, min=0, max=1, subtype="FACTOR",
                                  update=_lights_amount,
                                  description="0 shows the splats as captured, 1 lights them only with the "
                                              "lights in the scene")
    lights_roughness: FloatProperty(name="Roughness", default=1.0, min=0, max=1, subtype="FACTOR",
                                     description="Roughness to set: lower values give the lit splats a "
                                                 "highlight. Press Set on Segment or Set on Object to use it")
    lights_metallic: FloatProperty(name="Metallic", default=0.0, min=0, max=1, subtype="FACTOR",
                                    description="Metallic to set: higher values make the lit splats reflect "
                                                "like metal. Press Set on Segment or Set on Object to use it")
    fill_keep_junk: BoolProperty(name="Keep Leftovers", default=True,
                                 description="Put the splats removed from above the ground into a hidden "
                                             "object named after the extracted one, ending in _under")


classes = (SPLATSAM_StatLine, SPLATSAM_Point, SPLATSAM_Segment, SPLATSAM_ObjectData, SPLATSAM_Settings)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.splat_sam3 = PointerProperty(type=SPLATSAM_ObjectData)
    bpy.types.Scene.splat_sam3 = PointerProperty(type=SPLATSAM_Settings)
    bpy.types.WindowManager.splat_sam3_stats = CollectionProperty(type=SPLATSAM_StatLine)
    bpy.types.WindowManager.splat_sam3_stats_index = IntProperty()


def unregister():
    del bpy.types.WindowManager.splat_sam3_stats_index
    del bpy.types.WindowManager.splat_sam3_stats
    del bpy.types.Scene.splat_sam3
    del bpy.types.Object.splat_sam3
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
