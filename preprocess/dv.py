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

    # 파일 읽기 및 Visualizer 설정
    # DAVIS 346 해상도(346x260)를 자동으로 가져옵니다.
    reader = dv.io.MonoCameraRecording(args.input)
    visualizer = dv.visualization.EventVisualizer(reader.getEventResolution())

    # 이미지 분석 결과 추출된 정확한 배경색 값: 192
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

    print(f"변환 시작: {args.output}")
    while reader.isRunning():
        batch = reader.getNextEventBatch()
        if batch is not None:
            slicer.accept(batch)

    print("모든 프레임 변환 완료!")


if __name__ == "__main__":
    main()
