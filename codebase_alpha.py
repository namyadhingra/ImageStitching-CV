# this is Assignment-1 of Computer Vision
# writing code for image stitching using SIFT and RANSAC
# This implementation demonstrates the pipeline for 3 images.
# It can be generalized by chaining homographies for N images.

import cv2
import numpy as np
import matplotlib.pyplot as plt


def cylindrical_warp(img, f):
    # Cylindrical projection using inverse mapping + bilinear interpolation
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    cyl = np.zeros_like(img)

    for y in range(h):
        for x in range(w):
            theta = (x - cx) / f
            h_ = (y - cy) / f

            X = np.sin(theta)
            Z = np.cos(theta)
            Y = h_

            x_src = f * X / Z + cx
            y_src = f * Y / Z + cy

            if 0 <= x_src < w-1 and 0 <= y_src < h-1:
                x0, y0 = int(x_src), int(y_src)
                dx, dy = x_src - x0, y_src - y0

                # bilinear interpolation
                cyl[y, x] = (
                    (1-dx)*(1-dy)*img[y0, x0] +
                    dx*(1-dy)*img[y0, x0+1] +
                    (1-dx)*dy*img[y0+1, x0] +
                    dx*dy*img[y0+1, x0+1]
                )

    return cyl.astype(np.uint8)
# previously i used "cyl[y, x] = img[y_img, x_img]" for cylindrical warping
# it caused blurring due to holes and overwriting

# first loading images
def input_images(names, scale=0.5):
    images= []

    for name in names:
        img = cv2.imread(name)
        # a little troubleshooting
        if img is None:
            print(f"Error loading image : {name}")
            continue

        if scale !=1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            # resizing was needed since before resizing it was: (len(kp1), len(kp2) = (262039, 294680))
            # 'None' means no specific output size given
            # interpolation=cv2.INTER_AREA: 'INTER_AREA' uses pixel area relation for resampling, basically computing avg of pixel values in area of input image that maps to a pixel in output image
            # 'interpolation' means how to compute pixel values in the resized image

        images.append(img) #appending 'img' to 'images' list
    return images

# loading the images: taken from behind LHC
image_paths = ["img_1.jpg", "img_2.jpg", "img_3.jpg"]

original_images = input_images(image_paths, scale=0.5) # to maintain org images for later

# choose focal length for cylindrical projection
h, w = original_images[0].shape[:2]
f = 0.8 * w # heuristic for phone camera

# apply cylindrical projection BEFORE SIFT
cyl_images = [cylindrical_warp(img, f) for img in original_images]

# display images for verification
fig, axes = plt.subplots (1, 3, figsize=(15, 5))
# 1 is row, 3 is column, 15 is width, 5 is height

for i, img in enumerate(original_images):
    axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # cv2.cvtColor - converts colour space from BGR to RGB for correct display in matplotlib
    # converting colour space means changing the way colours are represented in image
    # BGR is the default colour space used by OpenCV, BUT RGB is kinda usually used in other libraries; like matplotlib
    axes[i].set_title(f"Image {i+1}")
plt.tight_layout()
plt.show()

# visualize planar vs cylindrical projection
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i in range(3):
    axes[0, i].imshow(cv2.cvtColor(original_images[i], cv2.COLOR_BGR2RGB))
    axes[0, i].set_title(f"Original Image {i+1}")

    axes[1, i].imshow(cv2.cvtColor(cyl_images[i], cv2.COLOR_BGR2RGB))
    axes[1, i].set_title(f"Cylindrical Image {i+1}")

for ax in axes.flatten():
    ax.axis("off")

plt.tight_layout()
plt.show()
images_for_stitching = cyl_images

# now comgin to SIFT feature detection and description
def extract_sift_features(images):
    # detects keypoints and computes descriptors using SIFT
    # Keypoints: Specific (x, y) locations like corners or edges
    # Descriptors: 128-dimensional vectors describing the neighborhood of a keypoint
    
    sift = cv2.SIFT_create(nfeatures= 4000) #SIFT_create() - func in OpenCV - ctreates SIFT object 
    # nfeatures= 4000 means it will detect up to 4000 keyppoints per image
    # tuneable parameter- more keypoints can improve matching but also increase computation time and may include more noise

    gray = cv2.cvtColor(images, cv2.COLOR_BGR2GRAY) # convert to grayscale for SIFT
    # SIFT needs grayscale (single channel) images because 
    # SIFT focuses on intensity changes, and they are more easily detected in a single channel

    keypoints, descriptors = sift.detectAndCompute(gray, None) #gray- input image, None - mask (not used here)
    # will detect 'gray' image and compute keypoints and descriptors
    return keypoints, descriptors

kp1, des1 = extract_sift_features(images_for_stitching[0])
kp2, des2 = extract_sift_features(images_for_stitching[1])
kp3, des3 = extract_sift_features(images_for_stitching[2])

if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
    raise ValueError("Not enough SIFT descriptors for matching")
print(len(kp1), len(kp2))
# original values (before resizing: 262039 294680)


# now feature matching and RANSAC
def feature_matching(des1, des2):
    # this function finds matches/correspondences bw 2 images 
    # using the descriptors computed by SIFT and applies RANSAC to filter out outliers
    # essentially brute force matching

    # BFMatcher - Brute Force Matcher
    # it matches descrptors from one image to anotehr (computes distance bw them)
    # cv2.NORM_L2 is the standard distance metric for SIFT
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False) #crossCheck=False - knnMatch() and crossCheck=True cannot be used together.

    # k=2 finds 2 nearest neighbours for each descriptor
    matches  = bf.knnMatch(des1, des2, k=2)
    # Lowe's Ratio Test: Keep matches only if the best match is significantly 
    # better than the second best match (dist < 0.75 * second_dist)
    # removes ambiguous matches!!
    good_matches= []

    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)
    return good_matches
    # Note: Keypoints are not required for descriptor matching itself.
    # They are used later during homography estimation.

# Homography is used instead of affine because:
# - Camera rotates around optical center
# - Scene can be approximated as planar
# - Homography models perspective effects

def estimate_homography(kp1, kp2, matches, threshold=5.0, min_inliers=30): 
    # matches - list of good matches after Lowe's ratio test
    # threshold - distance threshold measured in pixels between projected points and actual 
    # threshold=5.0 means a point is an inlier if its projection error is < 5 pixels
    # for inlier vs outlier
    # min_inliers : minimum number of RANSAC inliers required to trust H

    if len(matches) < 4:
        raise ValueError("Not enough matches to compute homography; need AT LEAST 4.")
    
    # getting coordinates of matched keypoints
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2) 
    #queryIdx - index of keypoint in first image; m.queryIndex- gives index of keypoint in kp1 list
    # (-1 1 2): 2-> each point has 2 coordinates (x, y); 
    # 1-> each point is represented as a single row, OpenCV expects points as shape (N, 1, 2)
    # -1 ->NumPy automatically computes how many points N there are

    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    # dst_pts - coordinates of matched keypoints in second image; m.trainIdx - index of keypoint in kp2 list

    # findHomography finds the transformation matrix H
    # RANSAC is used to automatically ignore "bad" matches (outliers)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, threshold)
    # H - homography matrix; mask - binary mask indicating inliers (1) and outliers (0)
    if H is None:
        raise ValueError("Homography estimation failed (H is None).")
    
    inliers = mask.ravel().sum()
    if inliers < min_inliers:
        print(f"Warning: low inlier count ({inliers}) for homography estimation.")

    print(f"Total matches: {len(matches)}, Inliers after RANSAC: {inliers}")

    return H, mask

# matching between left and centre
good_matches = feature_matching(des1, des2)
H12, mask12 = estimate_homography(kp1, kp2, good_matches)

print (f"Found {len(good_matches)} matches between Image 1 (left) and Image 2 (centre).")
print(f"Estimated homography matrix H12:\n{H12}")

# matching between centre and right
good_matches_23 = feature_matching(des2, des3)
H23, mask23 = estimate_homography(kp2, kp3, good_matches_23)

print (f"Found {len(good_matches_23)} matches between Image 2 (centre) and Image 3 (right).")
print(f"Estimated homography matrix H23:\n{H23}")

# now warping to common perspective and blending
def get_image_corners(width, height):
    # return 4 corner points of an image - height, width
    # in the form expected by cv2.perspectiveTransform: (4, 1, 2)

    corners = np.float32([
        [0,0], # top-left
        [width, 0], # top-right
        [width, height], # bottom-right
        [0, height] # bottom-left
    ]).reshape(-1, 1, 2)
    return corners
# here width and height are obtained from the shape of the image (original_images[0].shape) which gives (height, width, channels)

def compute_panorama_size_and_translation(original_images, H12, H23):
    # computes output panorama size and translation matrix 
    # so that all warped images fit into single canvas with non-negative coordinates
    # non negative coordinates as in we want to avoid negative coordinates 
    # in the output panorama, which can happen if we directly warp images using homography matrices

    img1= original_images[0]
    img2= original_images[1]
    img3= original_images[2]

    h1, w1= img1.shape[:2] #[:2] gives 0 and 1 index of shape- height and width respectively
    # shape is (height, width, channels)
    h2, w2= img2.shape[:2]
    h3, w3= img3.shape[:2]

    # now corners in their own coordinate system
    corners1= get_image_corners(w1,h1) #corners of img1
    corners2= get_image_corners(w2,h2) #corners of img2
    corners3 =get_image_corners(w3,h3) #corners of img

    # centre image-reference frame- corners remain unchanged
    corners2in2 = corners2

    #map img1 corners to img2 coordinate frame usign H12 (1->2)
    corners1in2 =cv2.perspectiveTransform(corners1, H12)

    #inverting H23 to map img3 corners to img2 coordinate frame
    # (we need 3->2, but we have 2->3, so we invert it)
    H23inv = np.linalg.inv(H23)
    # map img3 corners to img2 coordinate frame using H23 (3->2)
    corners3in2= cv2.perspectiveTransform(corners3,H23inv)

    # combine all corners to find overall bounding box
    # issue: which to use, vstack or concatenate??
    # both work ig, going with concatenate for now
    # concatenate to find the global bounding box
    # use axis=0 to stack the points into one long list of (x,y) coordinates
    all_corners = np.concatenate((corners1in2, corners2in2, corners3in2), axis=0)

    # Extract x and y coordinates to find min/max
    xs = all_corners[:, 0, 0]
    ys = all_corners[:, 0, 1]

    x_min, x_max = np.min(xs), np.max(xs)
    y_min, y_max = np.min(ys), np.max(ys)
    # final dimensions
    pano_width = int(np.ceil(x_max - x_min)) # np.ceil - rounds up to nearest integer, ensures we have enough space for all pixels
    pano_height = int(np.ceil(y_max - y_min))

    #translation matrix - to shift entire coordinate system of panorama so that top-left corner is (0,0)
    # instead of (x_min, y_min) which could be negative
    # needed for opencv's warpPerspective
    translation_matrix = np.array([
        [1, 0, -x_min], # shift x by -x_min
        [0, 1, -y_min], # shift y by -y_min
        [0, 0, 1]
    ], dtype=np.float32)
    return pano_width, pano_height, translation_matrix, H23inv
    # H_final = Translation * H_original

def warp_and_blend_images(original_images, H12, H23):
    # warp img 1, 2, 3 into common panorama frame
    # uses img2 as reference, returns 3 warped images + size

    img1= original_images[0]
    img2= original_images[1]
    img3= original_images[2]
    #finding panorama size and translation matrix
    pano_width, pano_height, T, H23inv = compute_panorama_size_and_translation(original_images, H12, H23)

    # final homography for img1: T * H12
    # img2 is reference: H2_to_2= I (identity matrix because it maps to itself)

    H1_to_pano = T @ H12 # @ is matrix multiplication operator
    # 1->2 -> pano
    H2_to_pano = T @ np.eye(3, dtype=np.float32) # np.eye(3) - identity matrix of size 3x3
    # 2 -> pano
    H3_to_pano = T @ H23inv # 3->2 -> pano

    # warp images using cv2.warpPerspective
    warped_img1 = cv2.warpPerspective(img1, H1_to_pano, (pano_width, pano_height), flags=cv2.INTER_CUBIC)
    #warped_img2 = cv2.warpPerspective(img2, H2_to_pano, (pano_width, pano_height), flags=cv2.INTER_CUBIC)
    warped_img3 = cv2.warpPerspective(img3, H3_to_pano, (pano_width, pano_height), flags=cv2.INTER_CUBIC)
    warped_img2 = np.zeros((pano_height, pano_width, 3), dtype=np.uint8)

    tx = int(T[0, 2])
    ty = int(T[1, 2])

    h2, w2 = img2.shape[:2]
    warped_img2[ty:ty+h2, tx:tx+w2] = img2

    return warped_img1, warped_img2, warped_img3, pano_width, pano_height



warped_img1, warped_img2, warped_img3, pano_width, pano_height = \
    warp_and_blend_images(cyl_images, H12, H23)
print(f"Warped image dimensions: {warped_img1.shape}, {warped_img2.shape}, {warped_img3.shape}")
plt.figure(figsize=(15,10))
plt.imshow(cv2.cvtColor(warped_img2, cv2.COLOR_BGR2RGB))
plt.title("Warped Center Image BEFORE blending")
plt.axis("off")
plt.show()

def naive_overlay(warped_img1, warped_img2, warped_img3):
    # simple overlay without blending
    # assumes non-overlapping regions will be black (0,0,0) after warping
    # in overlapping regions, it will take pixel values from the last image (warped_img3) due to the order of overlay
    naive_pano = np.zeros_like(warped_img2)

    # Non-zero mask for each image (assumes black = no data)
    mask1 = (warped_img1 >0).any(axis=2)
    mask2 =(warped_img2> 0).any(axis=2)
    mask3= (warped_img3 >0).any(axis=2)

    # Overwrite order: left (1), then center (2), then right (3)
    naive_pano[mask1] = warped_img1[mask1]
    naive_pano[mask2] = warped_img2[mask2]
    naive_pano[mask3] = warped_img3[mask3]

    return naive_pano

naive_pano = naive_overlay(warped_img1, warped_img2, warped_img3)

plt.figure(figsize=(12, 5))
plt.imshow(cv2.cvtColor(naive_pano, cv2.COLOR_BGR2RGB))
plt.title("Naive panorama (direct overlay)")
plt.axis("off")
plt.show()

# masks and intensity matching
def compute_mask(warped_img):
    # compute binary mask where pixels are valid (non-black)
    return (warped_img > 0).any(axis=2).astype(np.uint8) # returns 1 for valid pixels, 0 for black pixels

def match_intensity(warped_img, reference_img, overlap_mask):

    # simple intensity matching by scaling the warped image to match the mean intensity of the reference image in the overlapping region
    # this is a very basic approach and can be improved with more sophisticated methods like histogram matching or gain compensation
    overlap= overlap_mask >0.5



    if overlap_mask.sum() < 10: # if very few overlapping pixels, skip matching to avoid noise
        return warped_img # no overlap, no need to match
    
    # compute mean intensity in the overlapping region for each channel
    src_vals = warped_img[overlap].astype(np.float32)
    ref_vals = reference_img[overlap].astype(np.float32)

    mean_src = np.mean(src_vals, axis=0)
    mean_ref = np.mean(ref_vals, axis=0)

    # compute scaling factor for each channel
    gain = mean_ref / (mean_src + 1e-6) # add small value to avoid division by zero

    # apply scaling to the warped image
    matched_img = warped_img.astype(np.float32)
    matched_img *= gain
    matched_img = np.clip(matched_img, 0, 255).astype(np.uint8) # clip values to valid range

    return matched_img
# feather blending of two images

def find_horizontal_overlap(mask_a, mask_b):
    overlap = mask_a & mask_b
    cols = np.where(np.any(overlap, axis=0))[0]

    if len(cols) == 0:
        return None, None

    return cols[0], cols[-1]

def alpha_blend(left, right, mask_left, mask_right):
    blended = right.copy()  # right = anchor image

    x_start, x_end = find_horizontal_overlap(mask_left, mask_right)
    if x_start is None:
        blended[mask_left == 1] = left[mask_left == 1]
        return blended

    width = x_end - x_start + 1
    t = np.linspace(0, 1, width).astype(np.float32)
    alpha = 0.5 * (1 + np.cos(np.pi * t))  # cosine falloff
    # using cosine instead of linear for smoother blending
    # cosine will calculate alpha values that start at 1 (fully left) and end at 0 (fully right) with a smooth transition in between

    for x in range(x_start, x_end + 1):
        a = alpha[x - x_start]

        col_mask = mask_left[:, x] & mask_right[:, x]
        for c in range(3):
            blended[col_mask, x, c] = (
                a * left[col_mask, x, c] +
                (1 - a) * right[col_mask, x, c]
            )

    # Hard copy non-overlap
    blended[(mask_left == 1) & (mask_right == 0)] = left[(mask_left == 1) & (mask_right == 0)]

    return blended.astype(np.uint8)

# full blended panorama
def blended_panorama(warped_img1, warped_img2, warped_img3):
    mask1 = compute_mask(warped_img1)
    mask2 = compute_mask(warped_img2)
    mask3 = compute_mask(warped_img3)

    # Match brightness (keep this – it helps seams)
    img1 = match_intensity(warped_img1, warped_img2, mask1 & mask2)
    img3 = match_intensity(warped_img3, warped_img2, mask3 & mask2)

    # Start from center (anchor)
    pano = warped_img2.copy()

    # Blend left → center
    pano = alpha_blend(img1, pano, mask1, mask2)

    # Blend right → center
    pano = alpha_blend(pano, img3, compute_mask(pano), mask3)

    return pano


better_pano = blended_panorama(warped_img1, warped_img2, warped_img3)

plt.figure(figsize=(12, 5))
plt.imshow(cv2.cvtColor(better_pano, cv2.COLOR_BGR2RGB))
plt.title("Blended panorama (seam reduced)")
plt.axis("off")
plt.show()

better_pano = blended_panorama(warped_img1, warped_img2, warped_img3)

plt.figure(figsize=(12, 5))
plt.imshow(cv2.cvtColor(better_pano, cv2.COLOR_BGR2RGB))
plt.title("Blended panorama (seam reduced)")
plt.axis("off")
plt.show()

def crop_black_borders(pano):
    #removes the black 'empty' borders resulting from warping to create
    #clean rectanglar final result

    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    contours, _= cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # contours means boundary of non-black region
        # get the largest contour which should correspond to the main stitched area
        c= max(contours, key=cv2.contourArea) #cv2.contourArea: computes area of contour, max finds the contour with largest area

        x, y, w, h = cv2.boundingRect(c) #boundingRect gives the bounding box of the contour
        return pano[y:y+h, x:x+w] #crop the panorama to the bounding box of the largest contour
        # y:y+h gives the vertical range (rows)
        # x:x+w gives the horizontal range (columns)

    return pano # if no contours found, return original panorama (should not happen in this case)


# executing cleanup
final_rect_pano = crop_black_borders(better_pano)

def generate_comparison_report(naive, final):
    # for a side by side comparison
    # they may have different dimensions due to cropping, so we will resize them to the same height for display

    hmin = min (naive.shape[0], final.shape[0]) # minimum height

    w_naive = int(naive.shape[1] * (hmin / naive.shape[0])) # width of naive image after resizing
    w_final = int(final.shape[1] * (hmin / final.shape[0])) # width of final image after resizing

    naive_resized = cv2.resize(naive, (w_naive, hmin))
    final_resized = cv2.resize(final, (w_final, hmin))

    comparison = np.concatenate((naive_resized, final_resized), axis=1) # concatenate horizontally
    # using np.concatenate (axis=1); axis=1 for horizontal concatenation; axis=0 for vertical concatenation

    plt.figure(figsize=(15, 10)) # 15= width, 10= height
    plt.imshow(cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB))
    plt.title("Comparison: Naive Overlay (Left) vs Blended Panorama (Right)")
    plt.axis("off")
    plt.show()

    #savinf final result
    cv2.imwrite("final_panorama.jpg", final)
    print("Final panorama saved as 'final_panorama.jpg'")
    cv2.imwrite("comparison_report.jpg", comparison)
    print("Comparison report saved as 'comparison_report.jpg'")

# generate final output!!!
generate_comparison_report(naive_pano, final_rect_pano)

