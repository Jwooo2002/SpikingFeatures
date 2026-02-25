import argparse
import dv_processing as dv
import cv2
import os
from datetime import timedelta


def main():
    parser = argparse.ArgumentParser(description="Convert .aedat4 event camera data to event frame images")
    parser.add_argument('--input', type=str, required=True, help='Input .aedat4 file path')
    parser.add_argument('--output', type=str, required=True, help='Output image directory')
    parser.add_argument('--acc_time', type=int, default=33000, help='Accumulation time in microseconds (default: 33000, ~30fps)')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Initialize reader and visualizer
    # DAVIS 346 resolution (346x260) is retrieved automatically
    reader = dv.io.MonoCameraRecording(args.input)
    visualizer = dv.visualization.EventVisualizer(reader.getEventResolution())

    # Background color value determined from image analysis: 192
    visualizer.setBackgroundColor((192, 192, 192))
    visualizer.setPositiveColor(dv.visualization.colors.white())
    visualizer.setNegativeColor(dv.visualization.colors.black())

    def save_frame(events):
        if events.size() > 0:
            frame = visualizer.generateImage(events)
            timestamp = events.getLowestTime()
            file_name = os.path.join(args.output, f"{timestamp}.png")
            cv2.imwrite(file_name, frame)

    slicer = dv.EventStreamSlicer()
    slicer.doEveryTimeInterval(timedelta(microseconds=args.acc_time), save_frame)

    print(f"Starting conversion: {args.output}")
    while reader.isRunning():
        batch = reader.getNextEventBatch()
        if batch is not None:
            slicer.accept(batch)

    print("All frames converted!")


if __name__ == "__main__":
    main()
