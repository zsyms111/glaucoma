// 明眸·青光眼筛查智能体 启动器（替代 启动.bat）
// 编译：C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /codepage:65001 /target:exe
//        /win32icon:launcher\mingmou.ico /out:明眸青光眼筛查智能体.exe launcher\MingmouLauncher.cs
// 只依赖 Windows 自带的 .NET Framework 4.x；exe 与 python\、app\ 放在同一目录。
using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

static class MingmouLauncher
{
    static int Main()
    {
        try { Console.OutputEncoding = new UTF8Encoding(false); } catch { }
        Console.Title = "明眸·青光眼筛查智能体（使用期间请不要关闭本窗口）";

        string root = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(root, "python", "python.exe");
        string server = Path.Combine(root, "app", "server.py");
        string port = Environment.GetEnvironmentVariable("APP_PORT");
        if (string.IsNullOrEmpty(port)) port = "5010";
        string url = "http://127.0.0.1:" + port + "/";

        if (!File.Exists(py) || !File.Exists(server))
            return Fail("没找到 python\\python.exe 或 app\\server.py。\n请把压缩包完整解压后，在解压出的文件夹里双击本程序（不要在压缩软件里直接运行）。");

        if (PortInUse(port))
        {
            if (Responds(url))
            {
                Console.WriteLine("程序已经在运行，直接打开浏览器：" + url);
                OpenBrowser(url);
                Thread.Sleep(1500);
                return 0;
            }
            return Fail("端口 " + port + " 被其他程序占用。请关闭之前打开的窗口后重试，\n或先设置环境变量 APP_PORT 换一个端口（例如 set APP_PORT=5020）。");
        }

        Console.WriteLine("正在启动青光眼筛查智能体，首次加载模型约需 10-30 秒，就绪后自动打开浏览器 " + url);
        Console.WriteLine("使用期间请不要关闭本窗口。");

        var psi = new ProcessStartInfo(py, "\"" + server + "\"");
        psi.UseShellExecute = false;
        psi.WorkingDirectory = root;
        psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        psi.EnvironmentVariables["APP_PORT"] = port;
        psi.EnvironmentVariables.Remove("PYTHONPATH");
        psi.EnvironmentVariables.Remove("PYTHONHOME");

        Process proc;
        try { proc = Process.Start(psi); }
        catch (Exception e) { return Fail("启动 Python 失败：" + e.Message); }

        var opener = new Thread(() =>
        {
            for (int i = 0; i < 90 && !proc.HasExited; i++)
            {
                if (Responds(url)) { OpenBrowser(url); return; }
                Thread.Sleep(1000);
            }
            if (!proc.HasExited) OpenBrowser(url);
        });
        opener.IsBackground = true;
        opener.Start();

        proc.WaitForExit();
        int code = proc.ExitCode;
        if (code != 0) return Fail("程序异常退出（代码 " + code + "），请把上面的报错截图反馈。");
        return 0;
    }

    static bool PortInUse(string port)
    {
        try
        {
            var l = new TcpListener(IPAddress.Loopback, int.Parse(port));
            l.Start();
            l.Stop();
            return false;
        }
        catch (SocketException) { return true; }
    }

    static bool Responds(string url)
    {
        try
        {
            var req = (HttpWebRequest)WebRequest.Create(url);
            req.Proxy = null;            // 不走系统代理：残留的失效代理会让本机请求也失败
            req.Timeout = 1000;
            using (req.GetResponse()) { }
            return true;
        }
        catch (WebException e) { return e.Response != null; }   // 有 HTTP 响应（哪怕 404）就算服务已就绪
        catch { return false; }
    }

    static void OpenBrowser(string url)
    {
        try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }
    }

    static int Fail(string msg)
    {
        Console.WriteLine();
        Console.WriteLine(msg);
        Console.WriteLine("按任意键关闭窗口……");
        try { Console.ReadKey(true); } catch { Thread.Sleep(10000); }
        return 1;
    }
}
