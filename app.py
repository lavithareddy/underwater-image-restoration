import gradio as gr
from restore import restore_image

def restore_gradio(input_img):
    output_path = "restored_image.jpg"
    restore_image(input_img, output_path)
    return output_path

iface = gr.Interface(
    fn=restore_gradio,
    inputs=gr.Image(type="filepath"),
    outputs=gr.Image(type="filepath"),
    title="Underwater Image Restoration",
    description="Upload an underwater image and get the restored version."
)

iface.launch()
