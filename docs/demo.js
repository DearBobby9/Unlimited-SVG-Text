const preview = document.querySelector('#label-preview');
const input = document.querySelector('#label-text');
const reset = document.querySelector('#reset-label');
const artwork = document.querySelector('#sample-svg').content.firstElementChild.cloneNode(true);
const label = artwork.querySelector('text[data-ocr="GA3Ox1,2"]');
const original = label.textContent;

if (window.location.protocol === 'https:') {
  const download = document.querySelector('#repair-download');
  const scriptUrl = download.href.replaceAll("'", '%27');
  document.querySelector('#repair-command').textContent =
    `uv run --no-build --script '${scriptUrl}' image.png existing.svg repaired.svg`;
  document.querySelector('#repair-instructions').replaceChildren(
    'On macOS, install ',
    document.querySelector('#repair-instructions a'),
    ' and run this command with your source image and SVG filenames.',
  );
}

artwork.setAttribute('viewBox', '408 146 158 63');
artwork.setAttribute('width', '158');
artwork.setAttribute('height', '63');
artwork.setAttribute('role', 'img');
artwork.setAttribute('aria-label', 'Editable pink label from the repaired SVG');
preview.replaceChildren(artwork);
input.value = original;

input.addEventListener('input', () => {
  label.textContent = input.value;
});

reset.addEventListener('click', () => {
  input.value = original;
  label.textContent = original;
  input.focus();
});
