
function [features, rowCounts] = extract_features(imageName, numberOfRows)

%% 1. Read the image
image = imread(imageName);
figure('Name', imageName);
imshow(image);
title('Original Image');

%% 2. Convert to grayscale
if size(image, 3) == 3
    grayImage = rgb2gray(image);
else
    grayImage = image;
end

%% 3. Convert to binary image
% Black background and white characters
binaryImage = ~imbinarize(grayImage);

% Remove small unwanted objects
binaryImage = bwareaopen(binaryImage, 10);

figure;
imshow(binaryImage);
title('Binary Image');

%% 4. Detect rows of handwritten characters
horizontalProjection = any(binaryImage, 2);
rowEdges = diff([false; horizontalProjection; false]);
rowStart = find(rowEdges == 1);
rowEnd = find(rowEdges == -1) - 1;

% Check the number of detected rows
if length(rowStart) ~= numberOfRows
    error('Expected %d rows but detected %d rows.', numberOfRows, length(rowStart));
end

%% 5. Segment individual characters
characters = {};
rowCounts = zeros(1, numberOfRows);

for r = 1:numberOfRows
    % Extract one row
    rowImage = binaryImage(rowStart(r):rowEnd(r), :);

    % Detect individual characters
    verticalProjection = any(rowImage, 1);
    columnEdges = diff([false, verticalProjection, false]);
    columnStart = find(columnEdges == 1);
    columnEnd = find(columnEdges == -1) - 1;
    rowCounts(r) = length(columnStart);

    for c = 1:rowCounts(r)
        % Extract one character
        character = rowImage(:, columnStart(c):columnEnd(c));

        % Remove surrounding empty space
        [y, x] = find(character);

        character = character(min(y):max(y), min(x):max(x));

        % Resize to 70 x 50 pixels
        character = imresize(character, [70, 50], 'nearest');

        % Store the character
        characters{end + 1} = character;
    end
end

%% 6. Extract 35 features from each character
numberOfCharacters = length(characters);
features = zeros(35, numberOfCharacters);

for k = 1:numberOfCharacters
    character = characters{k};
    featureIndex = 1;

    % Divide the image into 7 x 5 blocks
    for r = 1:7
        for c = 1:5
            % Extract a 10 x 10 block
            block = character((r-1)*10+1:r*10, (c-1)*10+1:c*10);

            % Calculate the fraction of foreground pixels
            features(featureIndex, k) = mean(block(:));
            featureIndex = featureIndex + 1;
        end
    end
end

%% 7. Display segmented characters
figure('Name', ['Segmented Characters: ', imageName]);

numberOfColumns = max(rowCounts);
characterIndex = 1;

for r = 1:numberOfRows
    for c = 1:rowCounts(r)
        position = (r-1)*numberOfColumns + c;
        subplot(numberOfRows, numberOfColumns, position);
        imshow(characters{characterIndex});
        title(num2str(characterIndex));
        characterIndex = characterIndex + 1;
    end
end

fprintf('\nImage: %s\n', imageName);
fprintf('Detected rows: %d\n', numberOfRows);
fprintf('Detected characters: %d\n', numberOfCharacters);
fprintf('Features per character: %d\n', size(features, 1));

end
