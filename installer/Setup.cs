using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

// Manifest is embedded at build time. No remote script is executed.
static class Setup {
    [STAThread] static void Main(string[] args) {
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        if(args.Length==1 && args[0]=="--self-test") {
            try { Wizard.SelfTest();Environment.ExitCode=0; } catch(Exception e) {Console.Error.WriteLine(e);Environment.ExitCode=1;} return;
        }
        if(args.Length==2 && args[0]=="--verify-only") {
            try { Wizard.Verify(args[1],CancellationToken.None);Environment.ExitCode=0; } catch(Exception e) {Console.Error.WriteLine(e);Environment.ExitCode=1;} return;
        }
        Application.Run(new Wizard());
    }
}

class Wizard:Form {
    const string Version="1.2.0";
    const string BaseUrl="https://github.com/mmax911110-lgtm/yushi-china-bird-recognition/releases/download/v1.2.0/";
    TextBox folder=new TextBox(),log=new TextBox();ProgressBar progress=new ProgressBar();
    Button browse=new Button(),install=new Button(),launch=new Button(),cancel=new Button();
    CheckBox terms=new CheckBox(),shortcut=new CheckBox();CancellationTokenSource cancellation;
    bool busy=false;Dictionary<string,object> manifest;string installedHome;
    JavaScriptSerializer json=new JavaScriptSerializer {MaxJsonLength=20000000};
    static Dictionary<string,object> Parse(string text) { return new JavaScriptSerializer {MaxJsonLength=20000000}.Deserialize<Dictionary<string,object>>(text); }
    static string EmbeddedManifest() {
        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("release-manifest.json"))
        using(var reader=new StreamReader(stream,Encoding.UTF8))return reader.ReadToEnd();
    }
    public Wizard() {
        manifest=Parse(EmbeddedManifest());Text="羽识 Yushi 1.2.0 安装向导";ClientSize=new Size(760,580);
        MinimumSize=new Size(780,620);StartPosition=FormStartPosition.CenterScreen;Font=new Font("Microsoft YaHei UI",10);
        BackColor=Color.FromArgb(244,246,237);AutoScaleMode=AutoScaleMode.Dpi;
        var title=new Label {Text="羽识 · 中国鸟类识别",Font=new Font(Font.FontFamily,22,FontStyle.Bold),ForeColor=Color.FromArgb(30,80,53),Location=new Point(24,20),Size=new Size(700,45)};
        var detail=new Label {Text="第四版 YOLO + 双 BioCLIP · 图鉴 · 本地档案 · 鸟声识别\nWindows x64；NVIDIA GPU 推荐，也可用较慢的 CPU。",Location=new Point(26,78),Size=new Size(710,55)};
        var pathLabel=new Label {Text="安装到新的空目录（不会覆盖旧程序或观鸟档案）",Location=new Point(26,145),Size=new Size(700,25)};
        folder.SetBounds(26,175,595,30);folder.Text=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs","Yushi",Version);
        browse.Text="浏览…";browse.SetBounds(630,173,100,34);browse.Click+=(s,e)=>{using(var dialog=new FolderBrowserDialog()) {if(dialog.ShowDialog()==DialogResult.OK)folder.Text=Path.Combine(dialog.SelectedPath,"Yushi-"+Version);}};
        var storage=new Label {Text=String.Format("需下载约 {0:F1} GiB，解压后约 {1:F1} GiB。建议预留至少 25 GiB。\n可把全部发布分卷放在本安装器旁进行离线安装。",Convert.ToInt64(manifest["archive_bytes"])/1073741824.0,Convert.ToInt64(manifest["uncompressed_bytes"])/1073741824.0),Location=new Point(26,218),Size=new Size(700,55)};
        terms.Text="我已阅读使用条款：原创贡献仅限非商业用途，第三方内容遵循各自许可。";terms.SetBounds(26,280,710,30);
        var link=new LinkLabel {Text="查看完整使用条款与第三方说明",Location=new Point(26,313),Size=new Size(500,25)};
        link.LinkClicked+=(s,e)=>Process.Start(new ProcessStartInfo("https://github.com/mmax911110-lgtm/yushi-china-bird-recognition/blob/main/USAGE.md"){UseShellExecute=true});
        shortcut.Text="安装后创建桌面快捷方式";shortcut.Checked=true;shortcut.SetBounds(26,345,600,27);
        progress.SetBounds(26,387,704,20);progress.Maximum=1000;
        log.Multiline=true;log.ReadOnly=true;log.ScrollBars=ScrollBars.Vertical;log.SetBounds(26,419,704,85);log.BackColor=Color.White;
        install.Text="开始安装";install.SetBounds(390,523,110,36);install.Click+=async(s,e)=>await StartInstall();
        cancel.Text="取消";cancel.SetBounds(510,523,100,36);cancel.Click+=(s,e)=>{if(busy){cancellation.Cancel();Message("正在停止，已下载文件将保留以便重试。");}else Close();};
        launch.Text="打开羽识";launch.Enabled=false;launch.SetBounds(620,523,110,36);launch.Click+=(s,e)=>Launch();
        Controls.AddRange(new Control[]{title,detail,pathLabel,folder,browse,storage,terms,link,shortcut,progress,log,install,cancel,launch});
        FormClosing+=(s,e)=>{if(busy){cancellation.Cancel();e.Cancel=true;Message("等待当前文件处理结束，请稍候…");}};
    }
    void Message(string text){if(IsDisposed)return;BeginInvoke(new Action(()=>{log.AppendText(text+Environment.NewLine);}));}
    void SetProgress(double value){if(!IsDisposed)BeginInvoke(new Action(()=>progress.Value=Math.Max(0,Math.Min(1000,(int)(value*1000)))));}
    static string Hash(string path) {using(var file=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read,1024*1024,FileOptions.SequentialScan))using(var h=SHA256.Create())return BitConverter.ToString(h.ComputeHash(file)).Replace("-","").ToLowerInvariant();}
    static string SafePath(string root,string relative) {
        if(Path.IsPathRooted(relative)||relative.Contains(":")||relative.Contains("\\"))throw new InvalidDataException("Invalid archive path");
        foreach(string part in relative.Split('/'))if(part=="..")throw new InvalidDataException("Invalid archive traversal");
        string path=Path.GetFullPath(Path.Combine(root,relative.Replace('/',Path.DirectorySeparatorChar)));
        if(!path.StartsWith(Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Archive path escaped destination");
        return path;
    }
    async Task StartInstall() {
        if(!terms.Checked){MessageBox.Show("请先阅读并接受使用条款。","安装向导");return;}
        if(!Environment.Is64BitOperatingSystem){MessageBox.Show("此版本需要 Windows 64 位。");return;}
        string target=Path.GetFullPath(folder.Text.Trim());bool createShortcut=shortcut.Checked;
        if(Directory.Exists(target)&&Directory.GetFileSystemEntries(target).Length>0){MessageBox.Show("目标目录已有文件，请选择新的空目录。旧数据不会被覆盖。");return;}
        busy=true;cancellation=new CancellationTokenSource();install.Enabled=browse.Enabled=folder.Enabled=terms.Enabled=false;
        try {
            await Task.Run(()=>InstallTo(target,cancellation.Token));installedHome=target;
            if(createShortcut) {try {CreateShortcut(target);}catch(Exception error){Message("快捷方式创建失败，可直接打开安装目录："+error.Message);}}
            launch.Enabled=true;Message("安装完成。所有程序文件已通过 SHA-256 核验。");SetProgress(1);
        } catch(OperationCanceledException){Message("安装已停止。下载缓存已保留；未覆盖任何旧程序。");}
        catch(Exception error){Message("安装未完成："+error.Message);MessageBox.Show(error.Message,"安装未完成");}
        finally{busy=false;install.Enabled=browse.Enabled=folder.Enabled=terms.Enabled=true;}
    }
    void InstallTo(string target,CancellationToken token) {
        var parent=Directory.CreateDirectory(Path.GetDirectoryName(target));
        long needed=2*Convert.ToInt64(manifest["archive_bytes"])+Convert.ToInt64(manifest["uncompressed_bytes"])+1073741824L;
        if(new DriveInfo(Path.GetPathRoot(parent.FullName)).AvailableFreeSpace<needed)throw new IOException("磁盘空间不足，请选择其他磁盘。");
        string cache=target+".downloads",staging=target+".installing";Directory.CreateDirectory(cache);
        if(Directory.Exists(staging))throw new IOException("检测到未完成安装目录："+staging+"。请检查后选择新的安装目录。");
        string archive=Path.Combine(cache,Convert.ToString(manifest["archive_name"]));var parts=(System.Collections.IList)manifest["parts"];
        long done=0,total=Convert.ToInt64(manifest["archive_bytes"]);
        if(!File.Exists(archive)||Hash(archive)!=Convert.ToString(manifest["archive_sha256"])) {
            using(var output=File.Create(archive+".joining"))foreach(object obj in parts) {
                token.ThrowIfCancellationRequested();var part=(Dictionary<string,object>)obj;string name=Convert.ToString(part["name"]);
                string path=Path.Combine(cache,name),expected=Convert.ToString(part["sha256"]);long size=Convert.ToInt64(part["bytes"]);
                Message("准备 "+name);
                if(!File.Exists(path)||new FileInfo(path).Length!=size||Hash(path)!=expected) {
                    string local=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,name);
                    if(File.Exists(local)) {if(new FileInfo(local).Length!=size||Hash(local)!=expected)throw new InvalidDataException("本地分卷校验失败："+name);path=local;}
                    else {
                        ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                        var request=(HttpWebRequest)WebRequest.Create(BaseUrl+Uri.EscapeDataString(name));request.UserAgent="YushiSetup/1.2.0";request.Timeout=120000;request.ReadWriteTimeout=120000;
                        using(var response=request.GetResponse())using(var input=response.GetResponseStream())using(var file=File.Create(path+".download")) {
                            byte[] buffer=new byte[1024*1024];int count;long received=0;
                            while((count=input.Read(buffer,0,buffer.Length))>0){token.ThrowIfCancellationRequested();file.Write(buffer,0,count);received+=count;SetProgress(.65*(done+received)/total);}
                        }
                        if(new FileInfo(path+".download").Length!=size||Hash(path+".download")!=expected)throw new InvalidDataException("下载校验失败："+name);
                        if(File.Exists(path))File.Delete(path);File.Move(path+".download",path);
                    }
                }
                using(var input=File.OpenRead(path))input.CopyTo(output,1024*1024);
                done+=size;SetProgress(.65*done/total);
            }
            if(File.Exists(archive))File.Delete(archive);File.Move(archive+".joining",archive);
        }
        if(Hash(archive)!=Convert.ToString(manifest["archive_sha256"]))throw new InvalidDataException("合并文件哈希不一致。");
        token.ThrowIfCancellationRequested();Directory.CreateDirectory(staging);Message("正在解压运行库、模型和图鉴…");
        using(var zip=ZipFile.OpenRead(archive)) {
            int index=0;foreach(var entry in zip.Entries) {
                token.ThrowIfCancellationRequested();string path=SafePath(staging,entry.FullName);
                if(entry.FullName.EndsWith("/")){Directory.CreateDirectory(path);continue;}
                Directory.CreateDirectory(Path.GetDirectoryName(path));entry.ExtractToFile(path,false);index++;
                if(index%200==0)SetProgress(.65+.2*index/zip.Entries.Count);
            }
        }
        Message("正在核验全部安装文件…");Verify(staging,token);
        File.WriteAllText(Path.Combine(staging,"yushi-installation.json"),json.Serialize(new {version=Version,release="v1.2.0",archive_sha256=manifest["archive_sha256"]}),Encoding.UTF8);
        if(Directory.Exists(target))Directory.Delete(target,false);Directory.Move(staging,target);
        Message("目录："+target);Message("下载缓存保留在："+cache+"；备份安装文件后可自行删除缓存以节省空间。");
    }
    public static int Verify(string root,CancellationToken token) {
        var doc=Parse(File.ReadAllText(Path.Combine(root,"package_manifest.json"),Encoding.UTF8));int count=0;
        Parallel.ForEach(((System.Collections.IEnumerable)doc["files"]).Cast<object>(),new ParallelOptions {MaxDegreeOfParallelism=4,CancellationToken=token},obj=> {
            token.ThrowIfCancellationRequested();var row=(Dictionary<string,object>)obj;
            string path=SafePath(root,Convert.ToString(row["path"]));
            if(!File.Exists(path)||new FileInfo(path).Length!=Convert.ToInt64(row["bytes"])||Hash(path)!=Convert.ToString(row["sha256"]))throw new InvalidDataException("文件核验失败："+row["path"]);
            Interlocked.Increment(ref count);
        });
        return count;
    }
    static void CreateShortcut(string root) {
        Type type=Type.GetTypeFromProgID("WScript.Shell");object shell=Activator.CreateInstance(type);
        string path=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),"羽识 Yushi 1.2.lnk");
        object shortcut=type.InvokeMember("CreateShortcut",BindingFlags.InvokeMethod,null,shell,new object[]{path});Type st=shortcut.GetType();
        st.InvokeMember("TargetPath",BindingFlags.SetProperty,null,shortcut,new object[]{Path.Combine(root,"鸟类识别.exe")});
        st.InvokeMember("WorkingDirectory",BindingFlags.SetProperty,null,shortcut,new object[]{root});st.InvokeMember("Save",BindingFlags.InvokeMethod,null,shortcut,null);
    }
    void Launch(){if(installedHome!=null)Process.Start(new ProcessStartInfo(Path.Combine(installedHome,"鸟类识别.exe")){WorkingDirectory=installedHome,UseShellExecute=true});}
    public static void SelfTest() {
        var m=Parse(EmbeddedManifest());if(Convert.ToString(m["version"])!=Version||((System.Collections.IList)m["parts"]).Count<1)throw new Exception("Bad embedded manifest");
        foreach(string bad in new[]{"../bad","C:/bad","/bad","bad:stream","x\\bad"}) {
            bool failed=false;try{SafePath(Path.GetTempPath(),bad);}catch(InvalidDataException){failed=true;}if(!failed)throw new Exception("Unsafe path accepted");
        }
    }
}
