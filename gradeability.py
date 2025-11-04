import cv2
import numpy as np
from scipy import ndimage
from skimage import filters
from skimage.morphology import disk
import warnings

warnings.filterwarnings('ignore')


class RetinalImageQualityAssessment:
    """
    Comprehensive retinal fundus image quality assessment system.
    Implements multiple gradeability checks for diabetic retinopathy screening.
    """

    def __init__(self, image_path):
        """
        Initialize with image path.

        Args:
            image_path: Path to the retinal fundus image
        """
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Cannot load image from {image_path}")

        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.green_channel = self.image[:, :, 1]  # Green channel is best for retinal vessels
        self.results = {}

    def assess_all_quality_metrics(self):
        """
        Run all quality assessment checks and return comprehensive results.

        Returns:
            dict: Dictionary containing all quality metrics and overall gradeability
        """
        self.results['focus_blur'] = self.check_focus_blur()
        self.results['illumination'] = self.check_illumination()
        self.results['contrast'] = self.check_contrast()
        self.results['field_of_view'] = self.check_field_of_view()
        self.results['artifacts'] = self.check_artifacts()
        self.results['color_fidelity'] = self.check_color_fidelity()
        self.results['vessel_visibility'] = self.check_vessel_visibility()
        self.results['noise_level'] = self.check_noise_level()

        # Overall gradeability decision
        self.results['overall_gradeable'] = self._determine_gradeability()

        return self.results

    # =====================================================================
    # 1. FOCUS / BLUR ASSESSMENT
    # =====================================================================

    def check_focus_blur(self):
        """
        Assess image focus using multiple metrics.

        Methods:
            - Variance of Laplacian
            - Tenengrad (Sobel-based gradient)
            - Frequency domain energy

        Returns:
            dict: Focus metrics and blur classification
        """
        # Variance of Laplacian
        laplacian_var = self._variance_of_laplacian()

        # Tenengrad measure
        tenengrad_score = self._tenengrad_measure()

        # Frequency domain energy
        fft_energy = self._frequency_domain_energy()

        # Decision thresholds (adjust based on dataset)
        laplacian_threshold = 100.0
        tenengrad_threshold = 500.0
        fft_threshold = 0.1

        is_sharp = (laplacian_var > laplacian_threshold and
                    tenengrad_score > tenengrad_threshold and
                    fft_energy > fft_threshold)

        return {
            'laplacian_variance': laplacian_var,
            'tenengrad_score': tenengrad_score,
            'fft_energy': fft_energy,
            'is_sharp': is_sharp,
            'focus_quality': 'Good' if is_sharp else 'Blurry'
        }

    def _variance_of_laplacian(self):
        """Compute variance of Laplacian operator."""
        laplacian = cv2.Laplacian(self.gray, cv2.CV_64F)
        return laplacian.var()

    def _tenengrad_measure(self):
        """Compute Tenengrad focus measure using Sobel gradients."""
        sx = cv2.Sobel(self.gray, cv2.CV_32F, 1, 0, ksize=5)
        sy = cv2.Sobel(self.gray, cv2.CV_32F, 0, 1, ksize=5)
        magnitude = cv2.magnitude(sx, sy)
        return magnitude.mean()

    def _frequency_domain_energy(self):
        """Compute high-frequency energy in frequency domain."""
        f_transform = np.fft.fft2(self.gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)

        # Calculate energy in high-frequency region
        rows, cols = self.gray.shape
        crow, ccol = rows // 2, cols // 2

        # Create mask for high frequencies (excluding center 10%)
        mask = np.ones((rows, cols), np.uint8)
        r = int(min(rows, cols) * 0.05)
        cv2.circle(mask, (ccol, crow), r, 0, -1)

        high_freq_energy = np.sum(magnitude_spectrum * mask) / np.sum(magnitude_spectrum)
        return high_freq_energy

    # =====================================================================
    # 2. ILLUMINATION / EXPOSURE ASSESSMENT
    # =====================================================================

    def check_illumination(self):
        """
        Assess illumination and exposure quality.

        Metrics:
            - Mean and median intensity per channel
            - Histogram spread
            - Percentage of saturated pixels

        Returns:
            dict: Illumination metrics and classification
        """
        # Intensity statistics
        mean_intensity = np.mean(self.gray)
        median_intensity = np.median(self.gray)

        # Histogram spread (standard deviation)
        hist_spread = np.std(self.gray)

        # Percentage of saturated pixels (too dark or too bright)
        total_pixels = self.gray.size
        underexposed_pixels = np.sum(self.gray < 20)
        overexposed_pixels = np.sum(self.gray > 235)

        underexposed_pct = (underexposed_pixels / total_pixels) * 100
        overexposed_pct = (overexposed_pixels / total_pixels) * 100
        saturated_pct = underexposed_pct + overexposed_pct

        # Decision criteria
        is_well_exposed = (30 < mean_intensity < 200 and
                           hist_spread > 30 and
                           saturated_pct < 10.0)

        exposure_status = 'Well-exposed'
        if mean_intensity < 30:
            exposure_status = 'Underexposed'
        elif mean_intensity > 200:
            exposure_status = 'Overexposed'
        elif saturated_pct > 10.0:
            exposure_status = 'High saturation'

        return {
            'mean_intensity': mean_intensity,
            'median_intensity': median_intensity,
            'histogram_spread': hist_spread,
            'underexposed_pct': underexposed_pct,
            'overexposed_pct': overexposed_pct,
            'saturated_pct': saturated_pct,
            'is_well_exposed': is_well_exposed,
            'exposure_status': exposure_status
        }

    # =====================================================================
    # 3. CONTRAST ASSESSMENT
    # =====================================================================

    def check_contrast(self):
        """
        Assess image contrast quality.

        Metrics:
            - RMS contrast
            - Michelson contrast
            - Local contrast using CLAHE enhancement metric
            - Contrast-to-noise ratio

        Returns:
            dict: Contrast metrics and classification
        """
        # RMS contrast
        rms_contrast = self._rms_contrast()

        # Michelson contrast
        michelson_contrast = self._michelson_contrast()

        # Local contrast improvement potential (CLAHE-based)
        local_contrast_score = self._local_contrast_score()

        # Contrast-to-noise ratio
        cnr = self._contrast_to_noise_ratio()

        # Decision criteria
        is_good_contrast = (rms_contrast > 30 and
                            michelson_contrast > 0.3 and
                            cnr > 5.0)

        return {
            'rms_contrast': rms_contrast,
            'michelson_contrast': michelson_contrast,
            'local_contrast_score': local_contrast_score,
            'contrast_to_noise_ratio': cnr,
            'is_good_contrast': is_good_contrast,
            'contrast_quality': 'Good' if is_good_contrast else 'Poor'
        }

    def _rms_contrast(self):
        """Compute RMS (Root Mean Square) contrast."""
        return np.std(self.gray)

    def _michelson_contrast(self):
        """Compute Michelson contrast."""
        max_intensity = np.max(self.gray)
        min_intensity = np.min(self.gray)
        if max_intensity + min_intensity == 0:
            return 0
        return (max_intensity - min_intensity) / (max_intensity + min_intensity)

    def _local_contrast_score(self):
        """
        Assess local contrast using CLAHE on green channel.
        Returns improvement metric.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(self.green_channel)

        # Measure contrast improvement
        original_std = np.std(self.green_channel)
        enhanced_std = np.std(enhanced)

        improvement = (enhanced_std - original_std) / original_std if original_std > 0 else 0
        return improvement

    def _contrast_to_noise_ratio(self):
        """Estimate contrast-to-noise ratio."""
        # Use vessel regions (bright) vs background (dark)
        # Simple approximation: top 25% vs bottom 25% intensity
        sorted_pixels = np.sort(self.green_channel.flatten())
        n_pixels = len(sorted_pixels)

        background = sorted_pixels[:n_pixels // 4]
        foreground = sorted_pixels[3 * n_pixels // 4:]

        mean_bg = np.mean(background)
        mean_fg = np.mean(foreground)
        std_bg = np.std(background)

        if std_bg == 0:
            return 0

        cnr = abs(mean_fg - mean_bg) / std_bg
        return cnr

    # =====================================================================
    # 4. FIELD OF VIEW / CENTERING ASSESSMENT
    # =====================================================================

    def check_field_of_view(self):
        """
        Assess field of view and image centering.

        Metrics:
            - Percentage of non-black pixels (retina area)
            - Centroid of bright retina area
            - Circular mask detection

        Returns:
            dict: Field of view metrics
        """
        # Create binary mask of retina region (non-black pixels)
        retina_mask = self._extract_retina_mask()

        # Calculate retina area percentage
        total_pixels = self.gray.shape[0] * self.gray.shape[1]
        retina_pixels = np.sum(retina_mask)
        retina_area_pct = (retina_pixels / total_pixels) * 100

        # Calculate centroid
        moments = cv2.moments(retina_mask.astype(np.uint8))
        if moments['m00'] != 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            cx, cy = self.gray.shape[1] // 2, self.gray.shape[0] // 2

        # Check if centroid is near image center
        img_center_x = self.gray.shape[1] // 2
        img_center_y = self.gray.shape[0] // 2

        centroid_offset = np.sqrt((cx - img_center_x) ** 2 + (cy - img_center_y) ** 2)
        max_dimension = max(self.gray.shape)
        offset_pct = (centroid_offset / max_dimension) * 100

        # Decision criteria
        is_well_centered = (retina_area_pct > 50 and
                            offset_pct < 10)

        return {
            'retina_area_percentage': retina_area_pct,
            'centroid_x': cx,
            'centroid_y': cy,
            'centroid_offset_pct': offset_pct,
            'is_well_centered': is_well_centered,
            'fov_quality': 'Good' if is_well_centered else 'Poor centering or partial FOV'
        }

    def _extract_retina_mask(self):
        """Extract binary mask of retina region."""
        # Threshold to separate retina from black background
        _, mask = cv2.threshold(self.gray, 10, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    # =====================================================================
    # 5. OCCLUSION / ARTIFACTS / GLARE DETECTION
    # =====================================================================

    def check_artifacts(self):
        """
        Detect occlusions, artifacts, and glare.

        Detects:
            - Saturated blobs (glare/reflections)
            - Large dark blobs (occlusions)
            - Sudden local intensity spikes

        Returns:
            dict: Artifact detection results
        """
        # Detect saturated regions (glare/specular highlights)
        saturated_mask = self.gray > 240
        saturated_blobs = self._detect_blobs(saturated_mask)

        # Detect dark occlusions
        dark_mask = self.gray < 15
        dark_blobs = self._detect_blobs(dark_mask)

        # Calculate artifact coverage
        total_pixels = self.gray.size
        saturated_coverage = (np.sum(saturated_mask) / total_pixels) * 100
        dark_coverage = (np.sum(dark_mask) / total_pixels) * 100

        # Local intensity variance (detect sudden spikes)
        local_variance = self._local_intensity_variance()

        # Decision criteria
        is_artifact_free = (saturated_coverage < 2.0 and
                            dark_coverage < 5.0 and
                            len(saturated_blobs) < 10 and
                            local_variance < 5000)

        return {
            'num_saturated_blobs': len(saturated_blobs),
            'saturated_coverage_pct': saturated_coverage,
            'num_dark_blobs': len(dark_blobs),
            'dark_coverage_pct': dark_coverage,
            'local_variance_score': local_variance,
            'is_artifact_free': is_artifact_free,
            'artifact_status': 'Clean' if is_artifact_free else 'Contains artifacts/occlusions'
        }

    def _detect_blobs(self, binary_mask):
        """Detect connected components (blobs) in binary mask."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_mask.astype(np.uint8), connectivity=8
        )

        # Filter small blobs (noise)
        min_blob_area = 50
        blobs = []
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area > min_blob_area:
                blobs.append({
                    'area': area,
                    'left': stats[i, cv2.CC_STAT_LEFT],
                    'top': stats[i, cv2.CC_STAT_TOP],
                    'width': stats[i, cv2.CC_STAT_WIDTH],
                    'height': stats[i, cv2.CC_STAT_HEIGHT]
                })

        return blobs

    def _local_intensity_variance(self):
        """Compute local intensity variance to detect artifacts."""
        # Use standard deviation filter
        kernel_size = 15
        local_std = ndimage.generic_filter(
            self.gray.astype(float),
            np.std,
            size=kernel_size
        )
        return np.mean(local_std)

    # =====================================================================
    # 6. COLOR FIDELITY / CHANNEL CHECKS
    # =====================================================================

    def check_color_fidelity(self):
        """
        Assess color fidelity and channel balance.

        Metrics:
            - Channel histograms
            - Green channel SNR
            - Green channel vessel contrast
            - Color balance ratios

        Returns:
            dict: Color fidelity metrics
        """
        b, g, r = cv2.split(self.image)

        # Channel statistics
        mean_b = np.mean(b)
        mean_g = np.mean(g)
        mean_r = np.mean(r)

        # Green channel SNR (signal-to-noise ratio)
        green_snr = self._green_channel_snr()

        # Color balance check (green should typically be dominant)
        green_dominance = mean_g / (mean_r + mean_b + mean_g)

        # Check for abnormal color cast
        rg_ratio = mean_r / mean_g if mean_g > 0 else 0
        bg_ratio = mean_b / mean_g if mean_g > 0 else 0

        is_color_balanced = (0.4 < rg_ratio < 1.2 and
                             0.3 < bg_ratio < 1.0 and
                             green_snr > 10)

        return {
            'mean_red': mean_r,
            'mean_green': mean_g,
            'mean_blue': mean_b,
            'green_channel_snr': green_snr,
            'green_dominance': green_dominance,
            'red_green_ratio': rg_ratio,
            'blue_green_ratio': bg_ratio,
            'is_color_balanced': is_color_balanced,
            'color_quality': 'Good' if is_color_balanced else 'Abnormal color balance'
        }

    def _green_channel_snr(self):
        """Estimate SNR of green channel."""
        # Signal: mean intensity of bright regions
        # Noise: std of dark regions
        threshold = np.percentile(self.green_channel, 25)
        noise_region = self.green_channel[self.green_channel < threshold]

        signal = np.mean(self.green_channel)
        noise = np.std(noise_region) if len(noise_region) > 0 else 1

        snr = signal / noise if noise > 0 else 0
        return snr

    # =====================================================================
    # 7. VESSEL VISIBILITY SCORE
    # =====================================================================

    def check_vessel_visibility(self):
        """
        Assess vessel visibility using vesselness filter.

        Uses Frangi vesselness filter on green channel.

        Returns:
            dict: Vessel visibility metrics
        """
        # Apply Frangi vesselness filter
        vesselness = self._frangi_vesselness()

        # Statistics of vesselness response
        vessel_mean = np.mean(vesselness)
        vessel_max = np.max(vesselness)
        vessel_std = np.std(vesselness)

        # Percentage of pixels with strong vessel response
        vessel_threshold = np.percentile(vesselness, 90)
        strong_vessel_pct = (np.sum(vesselness > vessel_threshold) / vesselness.size) * 100

        # Decision criteria
        is_vessels_visible = (vessel_mean > 0.05 and
                              vessel_std > 0.02 and
                              strong_vessel_pct > 5)

        return {
            'vesselness_mean': vessel_mean,
            'vesselness_max': vessel_max,
            'vesselness_std': vessel_std,
            'strong_vessel_pct': strong_vessel_pct,
            'is_vessels_visible': is_vessels_visible,
            'vessel_quality': 'Good vessel contrast' if is_vessels_visible else 'Poor vessel visibility'
        }

    def _frangi_vesselness(self):
        """
        Compute Frangi vesselness measure for vessel detection.
        Simplified implementation using Hessian eigenvalues.
        """
        # Normalize green channel
        img_normalized = self.green_channel.astype(float) / 255.0

        # Apply Frangi filter using skimage
        # Scale range corresponds to vessel widths (in pixels)
        vesselness = filters.frangi(
            img_normalized,
            sigmas=range(1, 8, 2),
            alpha=0.5,
            beta=0.5,
            gamma=15,
            black_ridges=False
        )

        return vesselness

    # =====================================================================
    # 8. NOISE LEVEL ASSESSMENT
    # =====================================================================

    def check_noise_level(self):
        """
        Estimate noise level in the image.

        Methods:
            - Noise estimation from flat patches
            - High-frequency energy ratio

        Returns:
            dict: Noise metrics
        """
        # Method 1: Estimate noise from local variance in flat regions
        noise_from_patches = self._estimate_noise_from_patches()

        # Method 2: High-frequency to low-frequency energy ratio
        hf_lf_ratio = self._high_freq_energy_ratio()

        # Decision criteria
        is_low_noise = (noise_from_patches < 15 and
                        hf_lf_ratio < 0.3)

        return {
            'noise_std_estimate': noise_from_patches,
            'high_freq_ratio': hf_lf_ratio,
            'is_low_noise': is_low_noise,
            'noise_quality': 'Low noise' if is_low_noise else 'High noise detected'
        }

    def _estimate_noise_from_patches(self):
        """
        Estimate noise standard deviation from flat patches.
        Uses the median of local standard deviations.
        """
        # Divide image into patches
        patch_size = 20
        h, w = self.green_channel.shape

        local_stds = []
        for i in range(0, h - patch_size, patch_size):
            for j in range(0, w - patch_size, patch_size):
                patch = self.green_channel[i:i + patch_size, j:j + patch_size]

                # Only consider relatively flat patches (low variance)
                patch_var = np.var(patch)
                if patch_var < 100:  # Flat region threshold
                    local_stds.append(np.std(patch))

        if len(local_stds) > 0:
            # Median of local stds is a robust noise estimate
            noise_estimate = np.median(local_stds)
        else:
            noise_estimate = 0

        return noise_estimate

    def _high_freq_energy_ratio(self):
        """Compute ratio of high-frequency to total energy."""
        f_transform = np.fft.fft2(self.green_channel)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)

        # Separate high and low frequency regions
        rows, cols = self.green_channel.shape
        crow, ccol = rows // 2, cols // 2

        # Low frequency mask (center region)
        lf_mask = np.zeros((rows, cols), np.uint8)
        r = int(min(rows, cols) * 0.1)
        cv2.circle(lf_mask, (ccol, crow), r, 1, -1)

        lf_energy = np.sum(magnitude * lf_mask)
        total_energy = np.sum(magnitude)

        hf_energy = total_energy - lf_energy
        ratio = hf_energy / total_energy if total_energy > 0 else 0

        return ratio

    # =====================================================================
    # OVERALL GRADEABILITY DECISION
    # =====================================================================

    def _determine_gradeability(self):
        """
        Determine overall gradeability based on all metrics.

        Returns:
            dict: Overall gradeability decision with reasons
        """
        failures = []

        if not self.results['focus_blur']['is_sharp']:
            failures.append('Poor focus/blur')

        if not self.results['illumination']['is_well_exposed']:
            failures.append('Poor illumination/exposure')

        if not self.results['contrast']['is_good_contrast']:
            failures.append('Low contrast')

        if not self.results['field_of_view']['is_well_centered']:
            failures.append('Poor field of view/centering')

        if not self.results['artifacts']['is_artifact_free']:
            failures.append('Contains artifacts/occlusions')

        if not self.results['color_fidelity']['is_color_balanced']:
            failures.append('Abnormal color balance')

        if not self.results['vessel_visibility']['is_vessels_visible']:
            failures.append('Poor vessel visibility')

        if not self.results['noise_level']['is_low_noise']:
            failures.append('High noise level')

        is_gradeable = len(failures) == 0

        # Determine gradeability level
        if is_gradeable:
            quality_level = 'Excellent - Fully gradeable'
        elif len(failures) <= 2:
            quality_level = 'Acceptable - Possibly gradeable'
        else:
            quality_level = 'Poor - Not gradeable'

        return {
            'is_gradeable': is_gradeable,
            'quality_level': quality_level,
            'failure_reasons': failures if failures else ['None'],
            'num_failures': len(failures)
        }

    def print_summary(self):
        """Print a formatted summary of all quality assessment results."""
        print("=" * 80)
        print("RETINAL FUNDUS IMAGE QUALITY ASSESSMENT REPORT")
        print("=" * 80)

        print("\n1. FOCUS / BLUR CHECK")
        print("-" * 80)
        fb = self.results['focus_blur']
        print(f"   Laplacian Variance:    {fb['laplacian_variance']:.2f}")
        print(f"   Tenengrad Score:       {fb['tenengrad_score']:.2f}")
        print(f"   FFT Energy:            {fb['fft_energy']:.4f}")
        print(f"   Status:                {fb['focus_quality']}")

        print("\n2. ILLUMINATION / EXPOSURE CHECK")
        print("-" * 80)
        ill = self.results['illumination']
        print(f"   Mean Intensity:        {ill['mean_intensity']:.2f}")
        print(f"   Histogram Spread:      {ill['histogram_spread']:.2f}")
        print(f"   Saturated Pixels:      {ill['saturated_pct']:.2f}%")
        print(f"   Status:                {ill['exposure_status']}")

        print("\n3. CONTRAST CHECK")
        print("-" * 80)
        con = self.results['contrast']
        print(f"   RMS Contrast:          {con['rms_contrast']:.2f}")
        print(f"   Michelson Contrast:    {con['michelson_contrast']:.4f}")
        print(f"   CNR:                   {con['contrast_to_noise_ratio']:.2f}")
        print(f"   Status:                {con['contrast_quality']}")

        print("\n4. FIELD OF VIEW / CENTERING CHECK")
        print("-" * 80)
        fov = self.results['field_of_view']
        print(f"   Retina Area:           {fov['retina_area_percentage']:.2f}%")
        print(f"   Centroid Offset:       {fov['centroid_offset_pct']:.2f}%")
        print(f"   Status:                {fov['fov_quality']}")

        print("\n5. ARTIFACTS / OCCLUSION CHECK")
        print("-" * 80)
        art = self.results['artifacts']
        print(f"   Saturated Blobs:       {art['num_saturated_blobs']}")
        print(f"   Saturated Coverage:    {art['saturated_coverage_pct']:.2f}%")
        print(f"   Dark Blobs:            {art['num_dark_blobs']}")
        print(f"   Status:                {art['artifact_status']}")

        print("\n6. COLOR FIDELITY CHECK")
        print("-" * 80)
        col = self.results['color_fidelity']
        print(f"   Green Channel SNR:     {col['green_channel_snr']:.2f}")
        print(f"   R/G Ratio:             {col['red_green_ratio']:.4f}")
        print(f"   B/G Ratio:             {col['blue_green_ratio']:.4f}")
        print(f"   Status:                {col['color_quality']}")

        print("\n7. VESSEL VISIBILITY CHECK")
        print("-" * 80)
        ves = self.results['vessel_visibility']
        print(f"   Vesselness Mean:       {ves['vesselness_mean']:.4f}")
        print(f"   Vesselness Std:        {ves['vesselness_std']:.4f}")
        print(f"   Strong Vessel %:       {ves['strong_vessel_pct']:.2f}%")
        print(f"   Status:                {ves['vessel_quality']}")

        print("\n8. NOISE LEVEL CHECK")
        print("-" * 80)
        noi = self.results['noise_level']
        print(f"   Noise Estimate (σ):    {noi['noise_std_estimate']:.2f}")
        print(f"   High Freq Ratio:       {noi['high_freq_ratio']:.4f}")
        print(f"   Status:                {noi['noise_quality']}")

        print("\n" + "=" * 80)
        print("OVERALL GRADEABILITY ASSESSMENT")
        print("=" * 80)
        overall = self.results['overall_gradeable']
        print(f"   Quality Level:         {overall['quality_level']}")
        print(f"   Gradeable:             {'YES' if overall['is_gradeable'] else 'NO'}")
        print(f"   Failed Checks:         {overall['num_failures']}")
        if overall['failure_reasons'][0] != 'None':
            print(f"   Failure Reasons:       {', '.join(overall['failure_reasons'])}")
        print("=" * 80)


# =====================================================================
# USAGE EXAMPLE
# =====================================================================

if __name__ == "__main__":
    import sys

    # Example usage
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Default test image path
        image_path = "/home/jaya/Downloads/diabetic-retinopathy-detection/sample/15_right.jpeg"
        print(f"Usage: python {sys.argv[0]} <image_path>")
        print(f"Using default path: {image_path}\n")

    try:
        # Initialize quality assessment
        qa = RetinalImageQualityAssessment(image_path)

        # Run all quality checks
        results = qa.assess_all_quality_metrics()

        # Print formatted summary
        qa.print_summary()

        # Optionally save results to JSON
        import json

        output_file = "quality_assessment_results.json"


        # Convert numpy types to native Python types for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_serializable(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj


        serializable_results = convert_to_serializable(results)

        with open(output_file, 'w') as f:
            json.dump(serializable_results, f, indent=4)

        print(f"\nDetailed results saved to: {output_file}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
