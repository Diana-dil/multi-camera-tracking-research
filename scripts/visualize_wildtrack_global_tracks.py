from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Создание split-screen видео WILDTRACK "
            "с одинаковыми global_id в двух камерах."
        )
    )

    parser.add_argument(
        "--global-observations",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--global-tracks",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/WILDTRACK"),
    )

    parser.add_argument(
        "--camera-a",
        default="C1",
    )

    parser.add_argument(
        "--camera-b",
        default="C3",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--panel-width",
        type=int,
        default=960,
    )

    parser.add_argument(
        "--show",
        choices=["cross-camera", "all"],
        default="cross-camera",
        help=(
            "cross-camera — показывать только ID, "
            "связанные между камерами."
        ),
    )

    parser.add_argument(
        "--min-global-observations",
        type=int,
        default=5,
        help=(
            "Минимальное суммарное число наблюдений "
            "global_id для отображения."
        ),
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 — обработать все общие кадры.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument("--start-frame-ordinal", type=int)
    parser.add_argument("--end-frame-ordinal", type=int)
    parser.add_argument("--show-local-ids", action="store_true")
    parser.add_argument("--highlight-global-id", type=int)
    parser.add_argument("--verified-gt-person", type=int)

    return parser.parse_args()


def normalize_frame_name(value: object) -> str:
    text = str(value).strip()

    if text.endswith(".0"):
        text = text[:-2]

    try:
        number = int(text)
    except ValueError:
        return Path(text).stem

    return f"{number:08d}"


def find_image(
    dataset_root: Path,
    camera: str,
    frame_name: str,
) -> Path:
    image_dir = (
        dataset_root
        / "Image_subsets"
        / camera
    )

    for extension in (
        ".png",
        ".jpg",
        ".jpeg",
    ):
        path = image_dir / (
            frame_name + extension
        )

        if path.exists():
            return path

    raise FileNotFoundError(
        f"Не найден кадр {frame_name} "
        f"для камеры {camera}."
    )


def color_for_id(
    global_id: int,
) -> tuple[int, int, int]:
    """
    Детерминированный яркий BGR-цвет.
    """
    rng = np.random.default_rng(
        global_id * 1009 + 17
    )

    color = rng.integers(
        low=70,
        high=256,
        size=3,
        dtype=np.uint8,
    )

    return tuple(
        int(value)
        for value in color
    )


def draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.60
    thickness = 2

    (
        text_width,
        text_height,
    ), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )

    x = max(0, x)
    y = max(
        text_height + baseline + 4,
        y,
    )

    top_left = (
        x,
        y - text_height - baseline - 6,
    )

    bottom_right = (
        x + text_width + 8,
        y + 2,
    )

    cv2.rectangle(
        image,
        top_left,
        bottom_right,
        color,
        thickness=-1,
    )

    brightness = (
        0.299 * color[2]
        + 0.587 * color[1]
        + 0.114 * color[0]
    )

    text_color = (
        (0, 0, 0)
        if brightness > 150
        else (255, 255, 255)
    )

    cv2.putText(
        image,
        text,
        (
            x + 4,
            y - baseline - 2,
        ),
        font,
        font_scale,
        text_color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def annotate_panel(
    image: np.ndarray,
    rows: pd.DataFrame,
    camera: str,
    frame_name: str,
    show_local_ids: bool = False,
    highlight_global_id: int | None = None,
    panel_width: int = 960,
    verified_gt_person: int | None = None,
) -> np.ndarray:
    if show_local_ids:
        return annotate_presentation_panel(image, rows, camera, frame_name,
                                           panel_width, highlight_global_id,
                                           verified_gt_person)
    annotated = image.copy()

    for row in rows.itertuples(
        index=False
    ):
        global_id = int(
            row.global_id
        )

        x1 = int(round(float(row.x1)))
        y1 = int(round(float(row.y1)))
        x2 = int(round(float(row.x2)))
        y2 = int(round(float(row.y2)))

        x1 = max(
            0,
            min(
                annotated.shape[1] - 1,
                x1,
            ),
        )

        y1 = max(
            0,
            min(
                annotated.shape[0] - 1,
                y1,
            ),
        )

        x2 = max(
            x1 + 1,
            min(
                annotated.shape[1],
                x2,
            ),
        )

        y2 = max(
            y1 + 1,
            min(
                annotated.shape[0],
                y2,
            ),
        )

        color = color_for_id(
            global_id
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            thickness=3,
        )

        label = f"G{global_id}"

        draw_label(
            annotated,
            label,
            x1,
            y1,
            color,
        )

    header = (
        f"{camera} | frame {frame_name} | "
        f"global objects: {len(rows)}"
    )

    cv2.rectangle(
        annotated,
        (0, 0),
        (
            annotated.shape[1],
            42,
        ),
        (20, 20, 20),
        thickness=-1,
    )

    cv2.putText(
        annotated,
        header,
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )

    return annotated


def annotate_presentation_panel(image, rows, camera, frame_name, panel_width,
                                highlighted_id=None, verified_gt_person=None):
    """Render every supplied observation; transforms coordinates for display only."""
    panel = resize_panel(image, panel_width)
    scale = panel_width / image.shape[1]
    header_height = 110
    result = cv2.copyMakeBorder(panel, header_height, 0, 0, 0,
                                cv2.BORDER_CONSTANT, value=(24, 18, 14))
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(result, f'{camera} | frame {frame_name} | observations: {len(rows)}',
                (14, 28), font, .65, (255, 255, 255), 2, cv2.LINE_AA)
    if highlighted_id is not None:
        selected = rows[rows.global_id == highlighted_id]
        local = ','.join(str(int(v)) for v in selected.track_id) or 'absent'
        cv2.putText(result, f'Selected identity: GLOBAL {highlighted_id} | {camera} LOCAL {local}',
                    (14, 60), font, .65, (255, 255, 255), 2, cv2.LINE_AA)
        if verified_gt_person is not None:
            cv2.putText(result, f'verified GT person = {verified_gt_person} (verification only)',
                        (14, 88), font, .45, (190, 190, 190), 1, cv2.LINE_AA)
    else:
        cv2.putText(result, 'All saved observations | same color = same predicted GLOBAL ID',
                    (14, 63), font, .5, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.putText(result, 'No interpolation, ID correction or GT boxes',
                    (14, 87), font, .45, (190, 190, 190), 1, cv2.LINE_AA)
    occupied=[]
    labels=[]
    ordered = rows.copy()
    ordered['_selected'] = ordered.global_id.eq(highlighted_id)
    ordered = ordered.sort_values('_selected', ascending=False, kind='stable')
    for row in ordered.itertuples(index=False):
        identity=int(row.global_id)
        color=color_for_id(identity)
        selected=identity==highlighted_id
        if highlighted_id is not None and not selected:
            color=tuple(int(c*.75) for c in color)
        x1,y1,x2,y2=(int(round(float(getattr(row,c))*scale)) for c in ('x1','y1','x2','y2'))
        y1+=header_height; y2+=header_height
        cv2.rectangle(result,(x1,y1),(x2,y2),color,6 if selected else 2)
        global_text=f'GLOBAL {identity}'
        local_text=f'LOCAL {int(row.track_id)}'
        width=max(cv2.getTextSize(global_text,font,.48,1)[0][0],cv2.getTextSize(local_text,font,.38,1)[0][0])+8
        candidates=[(x1,y1-33)]
        candidates += [(x1+dx*(width+6),y1-33-35*k) for k in range(5) for dx in (0,-1,1)]
        candidates += [(x1+dx*(width+6),y2+6+35*k) for k in range(4) for dx in (0,-1,1)]
        # Dense crowds still keep every label: use the nearest free label slot.
        grid=[(gx,gy) for gy in range(header_height,result.shape[0]-33,35)
              for gx in range(2,panel_width-width-1,width+6)]
        grid.sort(key=lambda xy:abs(xy[0]-x1)+abs(xy[1]-(y1-33)))
        candidates += grid
        tx,ty=max(2,min(x1,panel_width-width-2)),max(header_height,y1-33)
        for cx,cy in candidates:
            if cy<header_height or cy>result.shape[0]-34:
                continue
            cx=max(2,min(cx,panel_width-width-2))
            rectangle=(cx,cy,cx+width,cy+32)
            if not any(rectangle[0]<b[2] and rectangle[2]>b[0] and rectangle[1]<b[3] and rectangle[3]>b[1] for b in occupied):
                tx,ty=cx,cy;break
        occupied.append((tx,ty,tx+width,ty+32))
        labels.append((tx,ty,width,global_text,local_text,color,selected))
        if abs(ty-(y1-33))>5 or abs(tx-x1)>5:
            cv2.line(result,(tx+width//2,ty+32),(x1,y1),color,1)
    # Paint labels after all boxes/leader lines, so later observations cannot
    # overwrite the selected identity text or any other label.
    for tx,ty,width,global_text,local_text,color,selected in labels:
        cv2.rectangle(result,(tx,ty),(tx+width,ty+32),(15,15,15),-1)
        if selected:
            cv2.rectangle(result,(tx,ty),(tx+width,ty+32),color,1)
        cv2.putText(result,global_text,(tx+3,ty+13),font,.48,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(result,local_text,(tx+3,ty+28),font,.38,(235,235,235),1,cv2.LINE_AA)
    return result


def resize_panel(
    image: np.ndarray,
    panel_width: int,
) -> np.ndarray:
    scale = (
        panel_width
        / image.shape[1]
    )

    panel_height = int(
        round(
            image.shape[0]
            * scale
        )
    )

    return cv2.resize(
        image,
        (
            panel_width,
            panel_height,
        ),
        interpolation=cv2.INTER_AREA,
    )


def main() -> None:
    args = parse_args()

    observations_path = (
        args.global_observations.resolve()
    )

    tracks_path = (
        args.global_tracks.resolve()
    )

    dataset_root = (
        args.dataset_root.resolve()
    )

    if not observations_path.exists():
        raise FileNotFoundError(
            observations_path
        )

    if not tracks_path.exists():
        raise FileNotFoundError(
            tracks_path
        )

    observations = pd.read_csv(
        observations_path
    )

    tracks = pd.read_csv(
        tracks_path
    )

    required_observation_columns = {
        "camera_id",
        "frame_index",
        "frame_name",
        "global_id",
        "x1",
        "y1",
        "x2",
        "y2",
    }

    missing = (
        required_observation_columns
        - set(observations.columns)
    )

    if missing:
        raise ValueError(
            "В global_observations.csv "
            "отсутствуют поля: "
            f"{sorted(missing)}"
        )

    observations = observations[
        observations["camera_id"].isin(
            [
                args.camera_a,
                args.camera_b,
            ]
        )
    ].copy()

    observations[
        "frame_index"
    ] = observations[
        "frame_index"
    ].astype(int)

    observations[
        "global_id"
    ] = observations[
        "global_id"
    ].astype(int)

    observations[
        "normalized_frame_name"
    ] = observations[
        "frame_name"
    ].apply(
        normalize_frame_name
    )

    global_observation_counts = (
        observations.groupby(
            "global_id"
        )
        .size()
    )

    allowed_global_ids = set(
        global_observation_counts[
            global_observation_counts
            >= args.min_global_observations
        ].index.astype(int)
    )

    if args.show == "cross-camera":
        cross_camera_ids = set(
            tracks.loc[
                tracks[
                    "is_cross_camera"
                ] == 1,
                "global_id",
            ].astype(int)
        )

        allowed_global_ids &= (
            cross_camera_ids
        )

    observations = observations[
        observations[
            "global_id"
        ].isin(
            allowed_global_ids
        )
    ].copy()

    all_observations = pd.read_csv(
        observations_path
    )

    all_observations = all_observations[
        all_observations[
            "camera_id"
        ].isin(
            [
                args.camera_a,
                args.camera_b,
            ]
        )
    ].copy()

    all_observations[
        "frame_index"
    ] = all_observations[
        "frame_index"
    ].astype(int)

    frames_a = set(
        all_observations.loc[
            all_observations[
                "camera_id"
            ] == args.camera_a,
            "frame_index",
        ]
    )

    frames_b = set(
        all_observations.loc[
            all_observations[
                "camera_id"
            ] == args.camera_b,
            "frame_index",
        ]
    )

    common_frames = sorted(
        frames_a & frames_b
    )
    if args.start_frame_ordinal is not None:
        common_frames = [f for f in common_frames if f >= args.start_frame_ordinal]
    if args.end_frame_ordinal is not None:
        common_frames = [f for f in common_frames if f <= args.end_frame_ordinal]

    if args.max_frames > 0:
        common_frames = common_frames[
            : args.max_frames
        ]

    if not common_frames:
        raise ValueError(
            "Нет общих кадров."
        )

    first_frame = common_frames[0]

    first_rows = all_observations[
        (
            all_observations[
                "camera_id"
            ] == args.camera_a
        )
        & (
            all_observations[
                "frame_index"
            ] == first_frame
        )
    ]

    if first_rows.empty:
        raise ValueError(
            "Не удалось определить первый кадр."
        )

    first_name = normalize_frame_name(
        first_rows.iloc[0][
            "frame_name"
        ]
    )

    first_image = cv2.imread(
        str(
            find_image(
                dataset_root,
                args.camera_a,
                first_name,
            )
        )
    )

    if first_image is None:
        raise RuntimeError(
            "Не удалось прочитать первый кадр."
        )

    first_panel = resize_panel(
        first_image,
        args.panel_width,
    )

    panel_height = (
        first_panel.shape[0]
    )
    if args.show_local_ids:
        panel_height += 110

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(args.output),
        fourcc,
        args.fps,
        (
            args.panel_width * 2,
            panel_height,
        ),
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Не удалось открыть VideoWriter."
        )

    try:
        for number, frame_index in enumerate(
            common_frames,
            start=1,
        ):
            rows_all_a = all_observations[
                (
                    all_observations[
                        "camera_id"
                    ] == args.camera_a
                )
                & (
                    all_observations[
                        "frame_index"
                    ] == frame_index
                )
            ]

            rows_all_b = all_observations[
                (
                    all_observations[
                        "camera_id"
                    ] == args.camera_b
                )
                & (
                    all_observations[
                        "frame_index"
                    ] == frame_index
                )
            ]

            if (
                rows_all_a.empty
                or rows_all_b.empty
            ):
                continue

            frame_name_a = normalize_frame_name(
                rows_all_a.iloc[0][
                    "frame_name"
                ]
            )

            frame_name_b = normalize_frame_name(
                rows_all_b.iloc[0][
                    "frame_name"
                ]
            )

            image_a = cv2.imread(
                str(
                    find_image(
                        dataset_root,
                        args.camera_a,
                        frame_name_a,
                    )
                )
            )

            image_b = cv2.imread(
                str(
                    find_image(
                        dataset_root,
                        args.camera_b,
                        frame_name_b,
                    )
                )
            )

            if (
                image_a is None
                or image_b is None
            ):
                raise RuntimeError(
                    f"Не удалось прочитать "
                    f"кадр {frame_index}."
                )

            rows_a = observations[
                (
                    observations[
                        "camera_id"
                    ] == args.camera_a
                )
                & (
                    observations[
                        "frame_index"
                    ] == frame_index
                )
            ]

            rows_b = observations[
                (
                    observations[
                        "camera_id"
                    ] == args.camera_b
                )
                & (
                    observations[
                        "frame_index"
                    ] == frame_index
                )
            ]

            panel_a = annotate_panel(
                image=image_a,
                rows=rows_a,
                camera=args.camera_a,
                frame_name=frame_name_a,
                show_local_ids=args.show_local_ids,
                highlight_global_id=args.highlight_global_id,
                panel_width=args.panel_width,
                verified_gt_person=args.verified_gt_person,
            )

            panel_b = annotate_panel(
                image=image_b,
                rows=rows_b,
                camera=args.camera_b,
                frame_name=frame_name_b,
                show_local_ids=args.show_local_ids,
                highlight_global_id=args.highlight_global_id,
                panel_width=args.panel_width,
                verified_gt_person=args.verified_gt_person,
            )

            panel_a = resize_panel(
                panel_a,
                args.panel_width,
            )

            panel_b = resize_panel(
                panel_b,
                args.panel_width,
            )

            if (
                panel_a.shape[0]
                != panel_height
            ):
                panel_a = cv2.resize(
                    panel_a,
                    (
                        args.panel_width,
                        panel_height,
                    ),
                )

            if (
                panel_b.shape[0]
                != panel_height
            ):
                panel_b = cv2.resize(
                    panel_b,
                    (
                        args.panel_width,
                        panel_height,
                    ),
                )

            combined = np.hstack(
                [
                    panel_a,
                    panel_b,
                ]
            )

            writer.write(
                combined
            )

            print(
                f"Video: "
                f"{number}/{len(common_frames)}",
                end="\r",
            )

    finally:
        writer.release()

    print()
    print(
        f"Displayed global IDs: "
        f"{len(allowed_global_ids)}"
    )
    print(
        f"Frames: {len(common_frames)}"
    )
    print(
        f"Video: {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
