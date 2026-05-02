from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter


# CONFIGURATION
MEDIAN_FILTER_RADIUS = 0  # Radius for median filter (size = 2*radius + 1)
BRIGHTNESS_FACTOR = 1.2   # >1 = brighter background
CONTRAST_FACTOR = 1.5     # >1 = crisper text
SHARPNESS_FACTOR = 1.2    # >1 = sharper edges


# Load Image
def load_images(folder_path: str) -> list[tuple[Image.Image, str]]:
  images = []
  folder = Path(folder_path)
  
  for file_path in sorted(folder.iterdir()):
    if file_path.is_file():
      try:
        image = Image.open(file_path)
        images.append((image, file_path.name))
      except (IOError, OSError):
        continue
  return images


# Convert to grayscale to remove color noise
def convert_to_grayscale(color_image: Image.Image) -> Image.Image:
  return color_image.convert("L")


# Apply median blur to reduce noise while preserving edges
def apply_median_blur(grayscale_image: Image.Image) -> Image.Image:
  filter_size = 2 * MEDIAN_FILTER_RADIUS + 1
  return grayscale_image.filter(ImageFilter.MedianFilter(size=filter_size))


# Increase brightness to lighten background
def adjust_brightness(image: Image.Image) -> Image.Image:
  return ImageEnhance.Brightness(image).enhance(BRIGHTNESS_FACTOR)


# Increase contrast to darken text and whiten background
def adjust_contrast(image: Image.Image) -> Image.Image:
  return ImageEnhance.Contrast(image).enhance(CONTRAST_FACTOR)


# Increase sharpness to restore edge definition
def adjust_sharpness(image: Image.Image) -> Image.Image:
  return ImageEnhance.Sharpness(image).enhance(SHARPNESS_FACTOR)


# Full preprocessing pipeline
def preprocess_image(original_image: Image.Image) -> Image.Image:
  grayscale_image = convert_to_grayscale(original_image)
  blurred_image = apply_median_blur(grayscale_image)
  brightened_image = adjust_brightness(blurred_image)
  contrasted_image = adjust_contrast(brightened_image)
  sharpened_image = adjust_sharpness(contrasted_image)
  return sharpened_image


# Helper functions for output
def create_comparison_image(original_image: Image.Image, processed_image: Image.Image) -> Image.Image:
  original_rgb = original_image.convert('RGB')
  processed_rgb = processed_image.convert("RGB")
  total_width = original_rgb.width + processed_rgb.width
  
  canvas = Image.new("RGB", (total_width, original_rgb.height), (180, 180, 180))
  canvas.paste(original_rgb, (0, 0))
  canvas.paste(processed_rgb, (original_rgb.width, 0))

  return canvas


def save_results(original_image: Image.Image, processed_image: Image.Image, filename: str, output_dir: str = "data/output") -> None:
  output_path = Path(output_dir)
  output_path.mkdir(parents=True, exist_ok=True)
  
  comparison = create_comparison_image(original_image, processed_image)
  comparison.save(output_path / f"comp_{filename}")
  processed_image.save(output_path / f"clean_{filename}")
  print(f"  ✓ comp_{filename}  |  clean_{filename}")


def show_results(original_image: Image.Image, processed_image: Image.Image) -> None:
  comparison = create_comparison_image(original_image, processed_image)
  comparison.show(title="Before  |  After")


# Main entry point
def main() -> None:
  input_dir = "data/input"
  images = load_images(input_dir)
  
  if not images:
    print(f"No images found in {input_dir}/")
    return

  for original_image, filename in images:
    print(f"Processing: {filename}")
    processed_image = preprocess_image(original_image)
    save_results(original_image, processed_image, filename)
    # show_results(original_image, processed_image)

  print("\nDone. Results saved to data/output/")



main()
