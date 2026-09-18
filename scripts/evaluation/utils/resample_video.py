import argparse
import subprocess


def resample_video(src, out, fps):
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", src,
            "-r", str(fps),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            out,
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resample a video to a fixed frame rate.")
    parser.add_argument("src", help="path to source video")
    parser.add_argument("out", help="path to write resampled video")
    parser.add_argument("--fps", type=float, default=10, help="target frame rate (default: 10)")
    args = parser.parse_args()

    resample_video(args.src, args.out, args.fps)
    print(f"wrote {args.out} at {args.fps} fps")
