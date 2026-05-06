#target illustrator

/*
  Illustrator launcher for forged-carbon-vectorizer.

  The Python/OpenCV CLI does the heavy image processing. This JSX only gathers
  user choices, runs Python, opens the resulting SVG as a new document, and
  reports the conversion summary.
*/

(function () {
  var scriptFile = new File($.fileName);
  var projectDir = scriptFile.parent.parent;

  // Illustrator may not inherit Terminal's PATH. If python3 is not found,
  // replace this with an absolute path, for example /opt/homebrew/bin/python3.
  var pythonCommand = "python3";

  var defaultInput = new File(projectDir.fsName + "/input/forged_carbon_scan.png");
  var defaultOutput = new Folder(projectDir.fsName + "/output");
  var pythonScript = new File(projectDir.fsName + "/src/forged_carbon_vectorizer.py");

  if (!pythonScript.exists) {
    alert("Python converter not found:\n" + pythonScript.fsName);
    return;
  }

  var inputFile = File.openDialog("Choose forged carbon scan image", "Images:*.jpg;*.jpeg;*.png", false);
  if (inputFile === null) {
    if (defaultInput.exists) {
      inputFile = defaultInput;
    } else {
      alert("No input selected and default input does not exist:\n" + defaultInput.fsName);
      return;
    }
  }

  var outputFolder = Folder.selectDialog("Choose output folder", defaultOutput);
  if (outputFolder === null) {
    outputFolder = defaultOutput;
  }
  if (!outputFolder.exists && !outputFolder.create()) {
    alert("Could not create output folder:\n" + outputFolder.fsName);
    return;
  }

  var minArea = askNumber("Minimum chip area", "100");
  if (minArea === null) return;
  var lineSpacing = askNumber("Hatching line spacing", "6");
  if (lineSpacing === null) return;
  var lineWidth = askNumber("Hatching line width", "0.3");
  if (lineWidth === null) return;
  var simplify = askNumber("Contour simplify amount", "2.0");
  if (simplify === null) return;
  var hatchCurve = askNumber("Fiber hatch curve amount (0 = straight, 0.38 = natural)", "0.38");
  if (hatchCurve === null) return;

  var command =
    "cd " + shellQuote(projectDir.fsName) +
    " && " + shellQuote(pythonCommand) +
    " " + shellQuote(pythonScript.fsName) +
    " --input " + shellQuote(inputFile.fsName) +
    " --output-dir " + shellQuote(outputFolder.fsName) +
    " --min-area " + minArea +
    " --line-spacing " + lineSpacing +
    " --line-width " + lineWidth +
    " --simplify " + simplify +
    " --hatch-curve " + hatchCurve +
    " --debug";

  var result = system.callSystem(command);
  var finalSvg = new File(outputFolder.fsName + "/05_combined_artwork.svg");
  var reportFile = new File(outputFolder.fsName + "/report.json");

  if (!finalSvg.exists) {
    alert(
      "Vectorization failed or did not produce 05_combined_artwork.svg.\n\n" +
      "Command output:\n" + result
    );
    return;
  }

  try {
    app.open(finalSvg);
  } catch (error) {
    alert("SVG was created, but Illustrator could not open it:\n" + finalSvg.fsName + "\n\n" + error);
    return;
  }

  verifyLayerNames();

  var summary = readReportSummary(reportFile);
  alert("Forged carbon vector artwork created.\n\n" + finalSvg.fsName + summary);

  function askNumber(label, defaultValue) {
    var value = prompt(label, defaultValue);
    if (value === null) return null;
    value = String(value).replace(/,/g, ".");
    if (isNaN(Number(value))) {
      alert(label + " must be a number.");
      return null;
    }
    return value;
  }

  function shellQuote(value) {
    return "'" + String(value).replace(/'/g, "'\\''") + "'";
  }

  function readReportSummary(file) {
    if (!file.exists) return "\n\nNo report.json found.";
    try {
      file.open("r");
      var text = file.read();
      file.close();
      var report = JSON.parse(text);
      return (
        "\n\nAccepted chips: " + report.accepted_chip_count +
        "\nRejected small regions: " + report.rejected_small_region_count +
        "\nHatching lines: " + report.hatching_line_count +
        "\nEstimated SVG paths: " + report.estimated_svg_path_count +
        "\nWarnings: " + (report.warnings && report.warnings.length ? report.warnings.join("; ") : "none")
      );
    } catch (error) {
      return "\n\nCould not read report.json:\n" + error;
    }
  }

  function verifyLayerNames() {
    try {
      var doc = app.activeDocument;
      var expected = [
        "dark_tone_chips",
        "mid_tone_chips",
        "light_tone_chips",
        "chip_boundaries",
        "fiber_hatching"
      ];
      for (var i = 0; i < expected.length; i++) {
        findPageItemByName(doc, expected[i]);
      }
    } catch (error) {
      // SVG group exposure differs across Illustrator versions. The SVG ids
      // remain in the file even if Illustrator does not expose them as layers.
    }
  }

  function findPageItemByName(container, name) {
    try {
      for (var i = 0; i < container.pageItems.length; i++) {
        if (container.pageItems[i].name === name) return container.pageItems[i];
      }
    } catch (error) {}
    return null;
  }
})();
