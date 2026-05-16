document.addEventListener('DOMContentLoaded', () => {
    const imageUpload = document.getElementById('imageUpload');
    const originalImagePreview = document.getElementById('originalImagePreview');
    const noImageSelected = document.getElementById('noImageSelected');
    const predictButton = document.getElementById('predictButton');
    const predictedDigitSpan = document.getElementById('predictedDigit');
    const probabilitiesList = document.getElementById('probabilitiesList');
    const loadingSpinner = document.getElementById('loading');
    const errorMessage = document.getElementById('errorMessage');
    const preprocessedImageDisplay = document.getElementById('preprocessedImageDisplay');
    const noPreprocessedImage = document.getElementById('noPreprocessedImage');

    let selectedFile = null;

    // Event listener for image upload input
    imageUpload.addEventListener('change', (event) => {
        selectedFile = event.target.files[0];
        if (selectedFile) {
            // Validate file type
            const validTypes = ['image/jpeg', 'image/png'];
            if (!validTypes.includes(selectedFile.type)) {
                displayError('Invalid file type. Please upload a JPG or PNG image.');
                resetUI();
                return;
            }

            // Validate file size (e.g., 5MB limit) - server also validates
            const MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024;
            if (selectedFile.size > MAX_FILE_SIZE_BYTES) {
                displayError('File size exceeds 5MB limit.');
                resetUI();
                return;
            }

            const reader = new FileReader();
            reader.onload = (e) => {
                originalImagePreview.src = e.target.result;
                originalImagePreview.style.display = 'block';
                noImageSelected.style.display = 'none';
                predictButton.disabled = false;
                clearResults();
            };
            reader.readAsDataURL(selectedFile);
        } else {
            resetUI();
        }
    });

    // Event listener for predict button
    predictButton.addEventListener('click', async () => {
        if (!selectedFile) {
            displayError('Please select an image first.');
            return;
        }

        loadingSpinner.style.display = 'block';
        predictedDigitSpan.textContent = 'Predicting...';
        probabilitiesList.innerHTML = '<li>Calculating...</li>';
        errorMessage.style.display = 'none';
        preprocessedImageDisplay.style.display = 'none';
        noPreprocessedImage.style.display = 'block';


        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('http://127.0.0.1:8000/predict', { // Ensure this matches your backend URL
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'An unknown error occurred during prediction.');
            }

            const result = await response.json();
            predictedDigitSpan.textContent = result.predicted_class;

            // Display probabilities
            probabilitiesList.innerHTML = ''; // Clear previous
            result.probabilities.forEach((prob, index) => {
                const listItem = document.createElement('li');
                listItem.innerHTML = `${index}: <span class="prob-value">${(prob * 100).toFixed(2)}%</span>`;
                probabilitiesList.appendChild(listItem);
            });

            // Display preprocessed image
            if (result.preprocessed_image) {
                preprocessedImageDisplay.src = result.preprocessed_image;
                preprocessedImageDisplay.style.display = 'block';
                noPreprocessedImage.style.display = 'none';
            }

        } catch (error) {
            console.error('Prediction failed:', error);
            displayError(`Prediction failed: ${error.message}`);
            predictedDigitSpan.textContent = 'N/A';
            probabilitiesList.innerHTML = '<li>N/A</li>';
        } finally {
            loadingSpinner.style.display = 'none';
        }
    });

    function resetUI() {
        originalImagePreview.style.display = 'none';
        originalImagePreview.src = '#'; // Clear src
        noImageSelected.style.display = 'block';
        predictButton.disabled = true;
        clearResults();
        selectedFile = null;
        imageUpload.value = ''; // Clear file input
    }

    function clearResults() {
        predictedDigitSpan.textContent = 'N/A';
        probabilitiesList.innerHTML = '<li>0: <span class="prob-value">N/A</span></li><li>1: <span class="prob-value">N/A</span></li><li>2: <span class="prob-value">N/A</span></li><li>3: <span class="prob-value">N/A</span></li><li>4: <span class="prob-value">N/A</span></li><li>5: <span class="prob-value">N/A</span></li><li>6: <span class="prob-value">N/A</span></li><li>7: <span class="prob-value">N/A</span></li><li>8: <span class="prob-value">N/A</span></li><li>9: <span class="prob-value">N/A</span></li>';
        errorMessage.style.display = 'none';
        preprocessedImageDisplay.style.display = 'none';
        noPreprocessedImage.style.display = 'block';
        loadingSpinner.style.display = 'none';
    }

    function displayError(message) {
        errorMessage.textContent = message;
        errorMessage.style.display = 'block';
        // Hide other results
        predictedDigitSpan.textContent = 'N/A';
        probabilitiesList.innerHTML = '<li>N/A</li>';
        preprocessedImageDisplay.style.display = 'none';
        noPreprocessedImage.style.display = 'block';
    }
});
