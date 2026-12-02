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

[assembly: AssemblyTitle("羽识 Yushi 下载与安装")]
[assembly: AssemblyProduct("Yushi China Bird Recognition")]
[assembly: AssemblyFileVersion("1.2.0.1")]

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
    Label stage=new Label(),transfer=new Label(),diskHint=new Label();
    bool busy=false;Dictionary<string,object> manifest;string installedHome;
    JavaScriptSerializer json=new JavaScriptSerializer {MaxJsonLength=20000000};
    static Dictionary<string,object> Parse(string text) { return new JavaScriptSerializer {MaxJsonLength=20000000}.Deserialize<Dictionary<string,object>>(text); }
    static string EmbeddedManifest() {
        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("release-manifest.json"))
        using(var reader=new StreamReader(stream,Encoding.UTF8))return reader.ReadToEnd();
    }
    public Wizard() {
        manifest=Parse(EmbeddedManifest());Text="羽识 Yushi 1.2.0 下载与安装";
        ClientSize=new Size(870,Math.Min(850,Screen.PrimaryScreen.WorkingArea.Height-80));
        MinimumSize=new Size(830,620);StartPosition=FormStartPosition.CenterScreen;Font=new Font("Microsoft YaHei UI",10);
        BackColor=Color.FromArgb(244,246,237);AutoScaleMode=AutoScaleMode.Dpi;
        var content=new Panel {Dock=DockStyle.Fill,AutoScroll=true,AutoScrollMinSize=new Size(810,780)};
        var footer=new FlowLayoutPanel {Dock=DockStyle.Bottom,Height=62,FlowDirection=FlowDirection.RightToLeft,Padding=new Padding(12,12,12,8),BackColor=Color.FromArgb(232,238,225)};
        var title=new Label {Text="羽识 · 中国鸟类识别",Font=new Font(Font.FontFamily,22,FontStyle.Bold),ForeColor=Color.FromArgb(30,80,53),Location=new Point(24,16),Size=new Size(790,44)};
        var detail=new Label {Text="自动下载完整软件和模型；不需要另装 Python，也不需要输入命令。",Location=new Point(26,66),Size=new Size(790,27)};
        var steps=new Label {Text="安装方法：按下面 3 步操作\n\n1. 选择新的空文件夹，例如 E:\\Apps\\Yushi-1.2.0。\n2. 阅读并勾选下方使用条款，点击底部“开始安装”。\n3. 等待下载 → 解压 → 校验；完成后点击“打开羽识”。",BackColor=Color.White,Padding=new Padding(14,10,8,8),Location=new Point(26,103),Size=new Size(790,156)};
        var pathLabel=new Label {Text="安装位置（必须是新目录或空文件夹，旧程序和观鸟档案不会被覆盖）",Location=new Point(26,275),Size=new Size(790,25)};
        folder.SetBounds(26,306,674,30);folder.Text=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs","Yushi",Version);
        browse.Text="浏览…";browse.SetBounds(710,303,106,36);browse.Click+=(s,e)=>{using(var dialog=new FolderBrowserDialog()) {if(dialog.ShowDialog()==DialogResult.OK)folder.Text=Path.Combine(dialog.SelectedPath,"Yushi-"+Version);}};
        diskHint.SetBounds(26,346,790,45);diskHint.ForeColor=Color.FromArgb(70,83,67);folder.TextChanged+=(s,e)=>UpdateDiskHint();UpdateDiskHint();
        var storage=new Label {Text=String.Format("下载约 {0:F1} GiB  ·  安装后约 {1:F1} GiB  ·  建议预留 25 GiB\n包含：第四版 YOLO、双 BioCLIP、图鉴、鸟声及完整运行环境。",Convert.ToInt64(manifest["archive_bytes"])/1073741824.0,Convert.ToInt64(manifest["uncompressed_bytes"])/1073741824.0),BackColor=Color.FromArgb(227,238,218),Padding=new Padding(12,10,8,8),Location=new Point(26,397),Size=new Size(790,68)};
        terms.Text="我已阅读使用条款：原创贡献仅限非商业用途，第三方内容遵循各自许可。";terms.SetBounds(26,478,790,30);
        var link=new LinkLabel {Text="查看完整使用条款与第三方说明",Location=new Point(26,514),Size=new Size(415,25)};
        link.LinkClicked+=(s,e)=>Process.Start(new ProcessStartInfo("https://github.com/mmax911110-lgtm/yushi-china-bird-recognition/blob/main/USAGE.md"){UseShellExecute=true});
        var help=new LinkLabel {Text="下载失败？查看窗口内安装说明",Location=new Point(478,514),Size=new Size(338,25)};
        help.LinkClicked+=(s,e)=>MessageBox.Show(this,
            "在线安装\n选空目录 → 勾选条款 → 点击“开始安装” → 等待“打开羽识”可用。\n安装器会下载约 5.2 GiB 的完整程序，不需要另装 Python。\n\n磁盘空间\n建议预留 25 GiB。默认位置在 C 盘，空间不足请改到 E 盘。\n下载缓存保存在安装目录旁，占用的是同一磁盘的空间。\n\n下载失败时\n检查网络是否能访问 GitHub，然后重新打开安装器重试。\n同一目录下已完成并通过校验的分卷可复用，未完成的当前分卷会重下。\n\n离线安装\n从发布页 Assets 下载 .zip.part001 到 .zip.part006 共六个分卷，\n保持文件名不变，把它们放在本安装器旁边，再运行安装器。\n由安装器自动合并、解压和校验，不要自行解压分卷。\n\n安装完成后\n点击“打开羽识”，以后使用桌面快捷方式。首次加载模型需要稍候。",
            "下载与离线安装说明",MessageBoxButtons.OK,MessageBoxIcon.Information);
        shortcut.Text="安装后创建桌面快捷方式";shortcut.Checked=true;shortcut.SetBounds(26,547,790,27);
        stage.Text="准备安装：请选择文件夹并勾选使用条款。";stage.Font=new Font(Font.FontFamily,11,FontStyle.Bold);stage.SetBounds(26,587,790,28);
        transfer.Text="点击“开始安装”后自动下载；下载分为 6 份，安装器会自动处理。";transfer.SetBounds(26,619,790,25);
        progress.SetBounds(26,650,790,18);progress.Maximum=1000;
        log.Multiline=true;log.ReadOnly=true;log.ScrollBars=ScrollBars.Vertical;log.SetBounds(26,681,790,83);log.BackColor=Color.White;
        install.Text="开始安装";install.Size=new Size(130,36);install.Click+=async(s,e)=>await StartInstall();
        cancel.Text="取消";cancel.Size=new Size(100,36);cancel.Click+=(s,e)=>{if(busy){cancellation.Cancel();Message("正在停止，已下载文件将保留以便重试。");}else Close();};
        launch.Text="打开羽识";launch.Enabled=false;launch.Size=new Size(130,36);launch.Click+=(s,e)=>Launch();
        footer.Controls.AddRange(new Control[]{launch,cancel,install});
        content.Controls.AddRange(new Control[]{title,detail,steps,pathLabel,folder,browse,diskHint,storage,terms,link,help,shortcut,stage,transfer,progress,log});
        Controls.Add(content);Controls.Add(footer);
        FormClosing+=(s,e)=>{if(busy){cancellation.Cancel();e.Cancel=true;Message("等待当前文件处理结束，请稍候…");}};
    }
    void UpdateDiskHint() {
        try {string root=Path.GetPathRoot(Path.GetFullPath(folder.Text.Trim()));var drive=new DriveInfo(root);
            diskHint.Text=String.Format("所选磁盘 {0}  可用 {1:F1} GiB；建议至少 25 GiB。\n默认路径在 C 盘，空间不足请改到 E 盘；下载缓存会放在安装目录旁。",root,drive.AvailableFreeSpace/1073741824.0);
        } catch {diskHint.Text="请输入有效的本地安装路径，例如 E:\\Apps\\Yushi-1.2.0。";}
    }
    void SetStage(string text,string detail){if(!IsDisposed)BeginInvoke(new Action(()=>{stage.Text=text;transfer.Text=detail;}));}
    void SetTransfer(string text){if(!IsDisposed)BeginInvoke(new Action(()=>transfer.Text=text));}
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
        string target;
        try {target=Path.GetFullPath(folder.Text.Trim());}catch(Exception error){MessageBox.Show("安装路径无效，请选择新的空目录。\n"+error.Message,"安装向导");return;}
        bool createShortcut=shortcut.Checked;
        if(Directory.Exists(target)&&Directory.GetFileSystemEntries(target).Length>0){MessageBox.Show("目标目录已有文件，请选择新的空目录。旧数据不会被覆盖。");return;}
        busy=true;cancellation=new CancellationTokenSource();install.Enabled=browse.Enabled=folder.Enabled=terms.Enabled=shortcut.Enabled=false;
        SetStage("准备安装：正在检查目录和磁盘空间…","接下来依次执行：1 下载 → 2 解压 → 3 校验。");
        try {
            await Task.Run(()=>InstallTo(target,cancellation.Token));installedHome=target;
            if(createShortcut) {try {CreateShortcut(target);}catch(Exception error){Message("快捷方式创建失败，可直接打开安装目录："+error.Message);}}
            launch.Enabled=true;Message("安装完成。所有程序文件已通过 SHA-256 核验。");SetProgress(1);
            SetStage("安装完成：点击右下角“打开羽识”。","以后可使用桌面快捷方式启动；首次加载识别模型需要稍候。");
        } catch(OperationCanceledException){Message("安装已停止。下载缓存已保留；未覆盖任何旧程序。");SetStage("安装已停止","已通过校验的分卷会保留；重试可复用，未完成的当前分卷会重下。");}
        catch(Exception error){Message("安装未完成："+error.Message);SetStage("安装未完成：请查看下方具体原因。","可点击上方“下载失败？”查看重试和离线安装说明。");MessageBox.Show(error.Message,"安装未完成");}
        finally{busy=false;install.Enabled=browse.Enabled=folder.Enabled=terms.Enabled=shortcut.Enabled=true;}
    }
    void InstallTo(string target,CancellationToken token) {
        var parent=Directory.CreateDirectory(Path.GetDirectoryName(target));
        long needed=2*Convert.ToInt64(manifest["archive_bytes"])+Convert.ToInt64(manifest["uncompressed_bytes"])+1073741824L;
        if(new DriveInfo(Path.GetPathRoot(parent.FullName)).AvailableFreeSpace<needed)throw new IOException("磁盘空间不足，请选择其他磁盘。");
        string cache=target+".downloads",staging=target+".installing";Directory.CreateDirectory(cache);
        if(Directory.Exists(staging))throw new IOException("检测到未完成安装目录："+staging+"。请检查后选择新的安装目录。");
        string archive=Path.Combine(cache,Convert.ToString(manifest["archive_name"]));var parts=(System.Collections.IList)manifest["parts"];
        long done=0,total=Convert.ToInt64(manifest["archive_bytes"]);int partIndex=0;
        SetStage("1 / 3 · 下载完整程序与模型","正在检查已下载文件；已有的有效分卷会直接复用。");
        if(!File.Exists(archive)||Hash(archive)!=Convert.ToString(manifest["archive_sha256"])) {
            using(var output=File.Create(archive+".joining"))foreach(object obj in parts) {
                partIndex++;
                token.ThrowIfCancellationRequested();var part=(Dictionary<string,object>)obj;string name=Convert.ToString(part["name"]);
                string path=Path.Combine(cache,name),expected=Convert.ToString(part["sha256"]);long size=Convert.ToInt64(part["bytes"]);
                Message("准备 "+name);
                SetTransfer(String.Format("正在准备第 {0} / {1} 份文件；已有有效文件将直接复用。",partIndex,parts.Count));
                if(!File.Exists(path)||new FileInfo(path).Length!=size||Hash(path)!=expected) {
                    string local=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,name);
                    if(File.Exists(local)) {if(new FileInfo(local).Length!=size||Hash(local)!=expected)throw new InvalidDataException("本地分卷校验失败："+name);path=local;}
                    else {
                        ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                        var request=(HttpWebRequest)WebRequest.Create(BaseUrl+Uri.EscapeDataString(name));request.UserAgent="YushiSetup/1.2.0";request.Timeout=120000;request.ReadWriteTimeout=120000;
                        using(var response=request.GetResponse())using(var input=response.GetResponseStream())using(var file=File.Create(path+".download")) {
                            byte[] buffer=new byte[1024*1024];int count;long received=0,lastUpdate=0;var timer=Stopwatch.StartNew();
                            while((count=input.Read(buffer,0,buffer.Length))>0){
                                token.ThrowIfCancellationRequested();file.Write(buffer,0,count);received+=count;
                                if(timer.ElapsedMilliseconds-lastUpdate>=250||received==size){
                                    lastUpdate=timer.ElapsedMilliseconds;SetProgress(.65*(done+received)/total);
                                    SetTransfer(String.Format("第 {0} / {1} 份 · 已处理 {2:F2} / {3:F2} GiB · 当前下载 {4:F1} MiB/s",partIndex,parts.Count,(done+received)/1073741824.0,total/1073741824.0,received/1048576.0/Math.Max(.001,timer.Elapsed.TotalSeconds)));
                                }
                            }
                        }
                        SetTransfer(String.Format("第 {0} / {1} 份下载完成，正在检查文件完整性…",partIndex,parts.Count));
                        if(new FileInfo(path+".download").Length!=size||Hash(path+".download")!=expected)throw new InvalidDataException("下载校验失败："+name);
                        if(File.Exists(path))File.Delete(path);File.Move(path+".download",path);
                    }
                }
                SetTransfer(String.Format("正在合并第 {0} / {1} 份文件；无需手工解压。",partIndex,parts.Count));
                using(var input=File.OpenRead(path))input.CopyTo(output,1024*1024);
                done+=size;SetProgress(.65*done/total);
            }
            if(File.Exists(archive))File.Delete(archive);File.Move(archive+".joining",archive);
        }
        SetTransfer("全部分卷已就绪，正在校验完整安装包…");
        if(Hash(archive)!=Convert.ToString(manifest["archive_sha256"]))throw new InvalidDataException("合并文件哈希不一致。");
        token.ThrowIfCancellationRequested();Directory.CreateDirectory(staging);Message("正在解压运行库、模型和图鉴…");
        SetProgress(.65);SetStage("2 / 3 · 解压程序、模型和图鉴","下载已完成；正在写入安装目录，这一阶段不再下载文件。");
        using(var zip=ZipFile.OpenRead(archive)) {
            int index=0;foreach(var entry in zip.Entries) {
                token.ThrowIfCancellationRequested();string path=SafePath(staging,entry.FullName);
                if(entry.FullName.EndsWith("/")){Directory.CreateDirectory(path);continue;}
                Directory.CreateDirectory(Path.GetDirectoryName(path));entry.ExtractToFile(path,false);index++;
                if(index%200==0){SetProgress(.65+.2*index/zip.Entries.Count);SetTransfer(String.Format("已解压 {0:N0} / {1:N0} 个文件，请保持窗口打开。",index,zip.Entries.Count));}
            }
        }
        SetProgress(.85);SetStage("3 / 3 · 检查所有安装文件","程序已解压；正在逐项校验完整性，此阶段不需要下载，请稍候。");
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
