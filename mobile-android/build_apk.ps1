$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ProjectDir
$AppDir = Join-Path $ProjectDir "app\src\main"
$AssetsDir = Join-Path $AppDir "assets"
$SamplesAssetsDir = Join-Path $AssetsDir "samples"
$BuildDir = Join-Path $ProjectDir "build"
$GenDir = Join-Path $BuildDir "gen"
$ObjDir = Join-Path $BuildDir "obj"
$ResZip = Join-Path $BuildDir "res.zip"
$UnalignedApk = Join-Path $BuildDir "app-unaligned.apk"
$AlignedApk = Join-Path $BuildDir "app-aligned.apk"
$FinalApk = Join-Path $BuildDir "OcuScanAI.apk"

# Locate Android SDK
$SdkDir = if ($env:ANDROID_HOME -and (Test-Path $env:ANDROID_HOME)) {
    $env:ANDROID_HOME
} else {
    Join-Path $env:LOCALAPPDATA "Android\Sdk"
}
if (-not (Test-Path $SdkDir)) { throw "Android SDK not found at $SdkDir" }

$PlatformDir = Get-ChildItem (Join-Path $SdkDir "platforms") | Sort-Object Name -Descending | Select-Object -First 1
$BuildToolsDir = Get-ChildItem (Join-Path $SdkDir "build-tools") | Sort-Object Name -Descending | Select-Object -First 1
$AndroidJar = Join-Path $PlatformDir.FullName "android.jar"

$Aapt2 = Join-Path $BuildToolsDir.FullName "aapt2.exe"
$D8 = Join-Path $BuildToolsDir.FullName "d8.bat"
$ZipAlign = Join-Path $BuildToolsDir.FullName "zipalign.exe"
$ApkSigner = Join-Path $BuildToolsDir.FullName "apksigner.bat"

# Locate JDK 17+
$JdkCandidates = @(
    $env:JAVA_HOME,
    (Join-Path $env:LOCALAPPDATA "jdk17\jdk-17.0.13+11"),
    "C:\Program Files\Android\Android Studio\jbr"
)
$JdkHome = $null
foreach ($c in $JdkCandidates) {
    if ($c -and (Test-Path (Join-Path $c "bin\javac.exe"))) {
        $JdkHome = $c
        break
    }
}
if (-not $JdkHome) {
    $found = Get-ChildItem "$env:LOCALAPPDATA\jdk*" -Recurse -Filter "javac.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { $JdkHome = Split-Path (Split-Path $found.FullName -Parent) -Parent }
}
if (-not $JdkHome) { throw "JDK javac.exe not found! Install JDK 17 or set JAVA_HOME." }

$env:JAVA_HOME = $JdkHome
$env:PATH = "$(Join-Path $JdkHome 'bin');$env:PATH"
$Javac = Join-Path $JdkHome "bin\javac.exe"
$Jar = Join-Path $JdkHome "bin\jar.exe"
$Keytool = Join-Path $JdkHome "bin\keytool.exe"

Write-Host "Using JDK              : $JdkHome"
Write-Host "Using Android Platform : $($PlatformDir.Name)"
Write-Host "Using Build-Tools      : $($BuildToolsDir.Name)"

# Sync latest ONNX models (FP32, FP16, INT8), reports, and sample PNGs into mobile assets
New-Item -ItemType Directory -Path $AssetsDir, $SamplesAssetsDir -Force | Out-Null
Copy-Item (Join-Path $RootDir "models\ocuscan_cnn_fp32.onnx") (Join-Path $AssetsDir "ocuscan_cnn_fp32.onnx") -Force
Copy-Item (Join-Path $RootDir "models\ocuscan_cnn_fp16.onnx") (Join-Path $AssetsDir "ocuscan_cnn_fp16.onnx") -Force
Copy-Item (Join-Path $RootDir "models\ocuscan_cnn_int8.onnx") (Join-Path $AssetsDir "ocuscan_cnn_int8.onnx") -Force
Copy-Item (Join-Path $RootDir "models\training_history.json") (Join-Path $AssetsDir "training_history.json") -Force
Copy-Item (Join-Path $RootDir "reports\evaluation_report.json") (Join-Path $AssetsDir "evaluation_report.json") -Force
Copy-Item (Join-Path $RootDir "data\samples\*.png") $SamplesAssetsDir -Force

if (Test-Path $BuildDir) { Remove-Item $BuildDir -Recurse -Force }
New-Item -ItemType Directory -Path $GenDir, $ObjDir -Force | Out-Null

# 1. Compile Android resources with aapt2
& $Aapt2 compile --dir (Join-Path $AppDir "res") -o $ResZip
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }

# 2. Link resources and generate R.java + base APK
$Manifest = Join-Path $AppDir "AndroidManifest.xml"
& $Aapt2 link -o $UnalignedApk -I $AndroidJar --manifest $Manifest --java $GenDir -A $AssetsDir $ResZip --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

# 3. Compile Java sources + generated R.java
$JavaFiles = @(Get-ChildItem (Join-Path $AppDir "java") -Recurse -Filter "*.java" | Select-Object -ExpandProperty FullName)
$JavaFiles += @(Get-ChildItem $GenDir -Recurse -Filter "*.java" | Select-Object -ExpandProperty FullName)
& $Javac -source 11 -target 11 -encoding UTF-8 -classpath $AndroidJar -d $ObjDir @JavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac compilation failed" }

# 4. Dex .class files -> classes.dex
$ClassFiles = @(Get-ChildItem $ObjDir -Recurse -Filter "*.class" | Select-Object -ExpandProperty FullName)
& $D8 --lib $AndroidJar --min-api 24 --output $BuildDir @ClassFiles
if ($LASTEXITCODE -ne 0) { throw "d8 dexing failed" }

# 5. Add classes.dex into APK
& $Jar -uf $UnalignedApk -C $BuildDir classes.dex
if ($LASTEXITCODE -ne 0) { throw "jar update failed" }

# 5b. Normalize Windows backslashes (\ -> /) and ensure resources.arsc & PNGs are STORED (method=0) for Android 11-15
$FixerJava = Join-Path $BuildDir "FixApkZip.java"
@"
import java.io.*;
import java.util.*;
import java.util.zip.*;

public class FixApkZip {
  public static void main(String[] args) throws Exception {
    try (ZipFile src = new ZipFile(args[0]);
         ZipOutputStream dst = new ZipOutputStream(new FileOutputStream(args[1]))) {
      Enumeration<? extends ZipEntry> entries = src.entries();
      while (entries.hasMoreElements()) {
        ZipEntry old = entries.nextElement();
        String name = old.getName().replace('\\', '/');
        byte[] data;
        try (InputStream is = src.getInputStream(old)) {
          ByteArrayOutputStream bos = new ByteArrayOutputStream();
          byte[] buf = new byte[8192];
          int r;
          while ((r = is.read(buf)) != -1) bos.write(buf, 0, r);
          data = bos.toByteArray();
        }
        ZipEntry ne = new ZipEntry(name);
        if ("resources.arsc".equals(name) || name.endsWith(".png")) {
          ne.setMethod(ZipEntry.STORED);
          ne.setSize(data.length);
          ne.setCompressedSize(data.length);
          CRC32 crc = new CRC32();
          crc.update(data);
          ne.setCrc(crc.getValue());
        } else {
          ne.setMethod(ZipEntry.DEFLATED);
        }
        dst.putNextEntry(ne);
        dst.write(data);
        dst.closeEntry();
      }
    }
  }
}
"@ | Set-Content $FixerJava -Encoding ASCII
$TempFixedApk = Join-Path $BuildDir "app-fixed.apk"
& $Javac -d $BuildDir $FixerJava
if ($LASTEXITCODE -ne 0) { throw "FixApkZip compile failed" }
& (Join-Path $JdkHome "bin\java.exe") -cp $BuildDir FixApkZip $UnalignedApk $TempFixedApk
if ($LASTEXITCODE -ne 0) { throw "FixApkZip run failed" }
Move-Item $TempFixedApk $UnalignedApk -Force

# 6. Zipalign APK
& $ZipAlign -f -p 4 $UnalignedApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

# 7. Sign APK with debug keystore
$Keystore = Join-Path $BuildDir "debug.keystore"
& $Keytool -genkey -noprompt -keystore $Keystore -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=OcuScan AI,O=TIN7127,C=ID"
if ($LASTEXITCODE -ne 0) { throw "keytool failed" }

& $ApkSigner sign --ks $Keystore --ks-pass pass:android --key-pass pass:android --out $FinalApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "apksigner failed" }

& $ApkSigner verify $FinalApk
if ($LASTEXITCODE -ne 0) { throw "apksigner verify failed" }

$ApkInfo = Get-Item $FinalApk
Write-Host ("SUCCESS: Built {0} ({1:N2} KB)" -f $ApkInfo.FullName, ($ApkInfo.Length / 1KB))
