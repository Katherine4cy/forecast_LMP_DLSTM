Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapEncoder, Windows.Graphics, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]

Function Await($WinRtTask, $ResultType) {
    $asTaskSpecialized = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTaskSpecialized.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}

# Try with specific English language
$lang = [Windows.Globalization.Language]::new("en-US")
$ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $ocrEngine) {
    Write-Host "English OCR not available, using default"
    $ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
Write-Host "OCR Engine: $($ocrEngine.RecognizerLanguage.DisplayName)"

$ocrResults = @()
for ($i = 1; $i -le 6; $i++) {
    $imgPath = "c:\Users\71755\Desktop\LMP_fore\ref_code3\image\$i.png"
    Write-Host "Processing image $i..."
    
    $imgFile = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile])
    $imgStream = Await ($imgFile.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($imgStream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    
    $result = Await ($ocrEngine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    
    $ocrResults += "=== IMAGE $i ==="
    foreach ($line in $result.Lines) {
        $ocrResults += $line.Text
    }
    $ocrResults += ""
    Write-Host "Done image $i - $($result.Lines.Count) lines"
}

$ocrResults | Out-File -FilePath "c:\Users\71755\Desktop\LMP_fore\ref_code3\ocr_results_en.txt" -Encoding UTF8
Write-Host "Saved to ocr_results_en.txt"
