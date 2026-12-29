"""Extract only the locked validation set. Run from CameraLab after the cold audit."""
import hashlib

from native_image import (cv2, np, torch, F, OUT, load, process, tensor,
                          Dinov2Model, SiglipVisionModel)
from quarter_extract import BASE, crop, threadpool_limits
from turn_extract import CLIPVisionModelWithProjection, linear_sum_assignment
from turn_input import ANGLES, development_ids
from validation_audit import selection
from warp_extract import resize
from clean_bounds import extrema


def front_features(clip, images, masks):
    """Match the masked CLIP crop, pooling, and input normalization in turn_extract."""
    fronts = np.where(masks[:, 0, :, :, None] > 0, images[:, 0], 255)
    parts = []
    for i in range(0, len(fronts), 16):
        pixels = np.stack([crop(im)[0] for im in fronts[i:i+16]])
        x = torch.from_numpy(pixels).cuda().permute(0, 3, 1, 2).float() / 255
        y = tensor(F.avg_pool2d(x, 2), [.48145466, .4578275, .40821073],
                   [.26862954, .26130258, .27577711])
        parts.append(F.normalize(clip(y).image_embeds).cpu().numpy())
    return np.vstack(parts)


def assign(clip, images, masks):
    dev = np.loadtxt(BASE/'turn-dev.csv', delimiter=',', dtype=int).T
    assert dev.shape == (3, 140) and set(dev.ravel()) == set(development_ids())
    # CLIP extracted the development fronts in hash order before grouping.
    order = sorted(development_ids(), key=lambda k: hashlib.sha256(str(k).encode()).digest())
    z = front_features(clip, *load(order))
    positions = {key: i for i, key in enumerate(order)}
    centers = np.stack([z[[positions[key] for key in row]].mean(0) for row in dev])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    # Fixed centers, no clustering or model fitting on validation images.
    similarity = front_features(clip, images, masks) @ centers.T
    slots = np.repeat(np.arange(3), 140)
    rows, cols = linear_sum_assignment(-similarity[:, slots])
    assert np.array_equal(rows, np.arange(420))
    return np.argsort(slots[cols], kind='stable')


def bounds(mask):
    kernel = np.ones((3, 3), 'u1')
    majority = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT) >= 5
    return extrema(majority if majority.any() else mask)


def embeddings(dino, siglip, frames):
    parts = []
    for i in range(0, len(frames), 16):
        x = torch.from_numpy(frames[i:i+16]).cuda().permute(0, 3, 1, 2).float() / 255
        a = F.normalize(siglip((x-.5)/.5).pooler_output)
        b = F.normalize(dino(tensor(x, [.485, .456, .406], [.229, .224, .225])).last_hidden_state[:, 0])
        parts.append((b.cpu().numpy(), a.cpu().numpy()))
    return tuple(map(np.vstack, zip(*parts)))


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    assert ANGLES == (0, 90, 180, 270)
    ids = np.asarray(selection(), dtype=int)
    assert len(set(ids)) == len(ids) == 420 and not set(ids).intersection(development_ids())
    images, masks = load(ids)
    clip = CLIPVisionModelWithProjection.from_pretrained(
        '../rewind-lab/models/clip', local_files_only=True).cuda().eval()
    order = assign(clip, images, masks)
    del clip
    result = dict(ids=ids[order].reshape(3, 140))
    flat = images[order].reshape(-1, 144, 192, 3)
    support = masks[order].reshape(-1, 144, 192)
    frames, p, v = map(np.stack, zip(*(process(item) for item in zip(flat, support))))
    v[:, :2] = np.stack([bounds(mask) for mask in support])
    v[:, 2:] = 0
    result.update(p=p, v=v, valid=p[:, 0, 0] > 0)
    dino = Dinov2Model.from_pretrained('models/dinov2-base', local_files_only=True).cuda().eval()
    siglip = SiglipVisionModel.from_pretrained('models/siglip2', local_files_only=True).cuda().eval()
    result['low'], result['sig'] = embeddings(dino, siglip, frames)
    for label, ratio in [('thin', .5), ('wide', 2)]:
        frames = np.stack([resize(im, mask, ratio) for im, mask in zip(flat, support)])
        result[label+'_low'], result[label+'_sig'] = embeddings(dino, siglip, frames)
    assert p.shape == (1680, 4, 6) and v.shape == (1680, 6)
    assert all(np.isfinite(x).all() for x in result.values())
    np.savez(OUT/'validation-input.npz', **result)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
