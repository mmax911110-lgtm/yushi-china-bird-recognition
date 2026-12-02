"""Lazy offline guide, per-bird archive and audio evidence window for the existing GUI."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import webbrowser
from .local_library import Catalog, Archive
from .audio_preview import prepare_preview, Player


def label(row):
    return f"{row.get('common_name') or ''}（{row.get('scientific_name') or row.get('name') or ''}）"


class LibraryWindow:
    def __init__(self,app,tab='guide'):
        self.app=app;self.root=app.package_root;P=app._px
        self.catalog=Catalog(self.root);self.archive=Archive(self.root)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='guide-preview')
        self.player=Player();self.future=None;self.generation=0;self.closed=False
        self.play_when_ready=False;self.spectrum_source=None;self.started_playing=None
        self.play_path=None;self.record_id=None;self.guide_row=None;self.audio_result=None;self.audio_path=None
        self.window=tk.Toplevel(app.window);self.window.title('羽识 · 本地图鉴 / 观鸟档案 / 鸟声证据')
        sw,sh=self.window.winfo_screenwidth(),self.window.winfo_screenheight()
        width=min(P(1320),sw-P(45));height=min(P(940),sh-P(90))
        self.window.geometry(f'{width}x{height}+{max(0,(sw-width)//2)}+{max(0,(sh-height)//2)}')
        self.window.minsize(min(P(1000),sw-P(45)),min(P(720),sh-P(90)))
        self.window.configure(bg='#f3f5ed');self.window.protocol('WM_DELETE_WINDOW',self.close)
        header=tk.Frame(self.window,bg='#203f32',padx=P(20),pady=P(12));header.pack(fill='x')
        tk.Label(header,text='中国鸟类 · 本地图鉴',font=(app.family,17,'bold'),bg='#203f32',fg='#f3f6eb').pack(side='left')
        tk.Label(header,text='照片  /  叫声  /  观鸟记录',font=(app.family,10),bg='#203f32',fg='#ccddc9').pack(side='left',padx=P(16))
        ttk.Button(header,text='回到照片识别',command=self.return_home).pack(side='right')
        style=ttk.Style(self.window)
        style.configure('FieldGuide.TNotebook',background='#f3f5ed',borderwidth=0)
        style.configure('FieldGuide.TNotebook.Tab',font=(app.family,11,'bold'),padding=(P(22),P(10)),background='#e1e8da',foreground='#36523e')
        style.map('FieldGuide.TNotebook.Tab',background=[('selected','#ffffff'),('active','#d1e4d1')],foreground=[('selected','#185b40')])
        self.tabs=ttk.Notebook(self.window,style='FieldGuide.TNotebook');self.tabs.pack(fill='both',expand=True,padx=P(14),pady=P(12))
        self.pages={}
        for key,title in [('guide','鸟类图鉴'),('archive','观鸟档案'),('audio','鸟声识别 / 证据')]:
            frame=ttk.Frame(self.tabs,padding=P(12));self.pages[key]=frame;self.tabs.add(frame,text=title)
        self.build_guide();self.build_archive();self.build_audio()
        self.preview_frame=ttk.Frame(self.window,padding=(P(4),P(2)))
        row=ttk.Frame(self.preview_frame);row.pack(fill='x')
        self.play_button=ttk.Button(row,text='▶ 播放叫声',style='Guide.Play.TButton',command=self.play,state='disabled');self.play_button.pack(side='left')
        ttk.Button(row,text='■ 停止',command=self.stop).pack(side='left',padx=P(7))
        self.play_progress=ttk.Progressbar(row,mode='determinate',maximum=1);self.play_progress.pack(side='left',fill='x',expand=True,padx=P(10))
        self.play_time=tk.StringVar(value='');ttk.Label(row,textvariable=self.play_time,width=12).pack(side='right')
        self.preview_status=tk.StringVar(value='选择鸟种，即可对照图片、叫声和声谱图。')
        self.preview_label=ttk.Label(self.preview_frame,textvariable=self.preview_status,wraplength=P(700),font=(app.family,9))
        self.preview_label.pack(fill='x',pady=(P(5),P(3)))
        self.spectrogram=ttk.Label(self.preview_frame,anchor='center');self.spectrogram.pack(fill='both',expand=True)
        self.preview_frame.bind('<Configure>',lambda event:self.render_spectrum())
        self.tabs.bind('<<NotebookTabChanged>>',self.tab_changed)
        self.show(tab);self.refresh_guide();self.refresh_archive()
        self.timer=self.window.after(80,self.poll)

    def show(self,tab='guide'):
        self.tabs.select(self.pages[tab]);self.window.deiconify();self.window.lift()
        if tab=='archive':self.refresh_archive()

    def text(self,parent):
        frame=ttk.Frame(parent);frame.pack(fill='both',expand=True)
        text=tk.Text(frame,wrap='word',font=('Microsoft YaHei UI',10),height=4,padx=12,pady=8)
        scroll=ttk.Scrollbar(frame,command=text.yview);text.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');text.pack(fill='both',expand=True);return text

    def put(self,widget,text):
        widget.configure(state='normal');widget.delete('1.0','end');widget.insert('end',text);widget.configure(state='disabled')

    def build_guide(self):
        from .guide_view import GuideView
        self.guide=GuideView(self,self.pages['guide'])
        self.query=self.guide.query;self.species=self.guide.tree

    def refresh_guide(self):self.guide.refresh()

    def select_species(self,event=None):self.guide.select_species(event)

    def zoom_guide(self,event=None):self.guide.zoom(event)

    def reference_audio(self):self.guide.reference_audio()

    def open_source(self):
        if self.guide_row and self.guide_row.get('source_urls'):webbrowser.open(self.guide_row['source_urls'][0])

    def build_archive(self):
        p=self.pages['archive'];row=ttk.Frame(p);row.pack(fill='x')
        self.archive_query=tk.StringVar()
        ttk.Entry(row,textvariable=self.archive_query,width=25).pack(side='left')
        for title,cmd in [('搜索',self.refresh_archive),('导入历史结果',self.import_history),('备份数据库',self.backup),('删除所选',self.delete),('撤销删除',self.undo)]:
            ttk.Button(row,text=title,command=cmd).pack(side='left',padx=3)
        self.archive_feedback=tk.StringVar(value='新识别结果自动存档；旧结果可从输出目录导入。重复导入不会增加记录。')
        ttk.Label(p,textvariable=self.archive_feedback,wraplength=1000).pack(anchor='w',pady=6)
        self.records=ttk.Treeview(p,columns=('kind','title','date','count'),show='headings',selectmode='extended',height=7)
        for key,title,width in [('kind','类型',65),('title','文件 / 标题',340),('date','时间',210),('count','鸟框 / 声音候选',140)]:
            self.records.heading(key,text=title);self.records.column(key,width=width)
        scroll=ttk.Scrollbar(p,command=self.records.yview);self.records.configure(yscrollcommand=scroll.set)
        self.records.pack(fill='both',expand=True,pady=8);scroll.pack(side='right',fill='y')
        self.records.bind('<<TreeviewSelect>>',self.select_record)
        self.records.bind('<Double-Button-1>',self.open_record)
        self.record_text=self.text(p)
        editor=ttk.Frame(p);editor.pack(fill='x',pady=8)
        self.meta={}
        for i,(key,title) in enumerate([('title','标题'),('location','地点'),('captured_at','观测时间（ISO）'),('notes','备注')]):
            ttk.Label(editor,text=title).grid(row=i//2*2,column=i%2,sticky='w')
            var=tk.StringVar();self.meta[key]=var
            ttk.Entry(editor,textvariable=var,width=45).grid(row=i//2*2+1,column=i%2,sticky='ew',padx=(0,12))
        editor.columnconfigure(0,weight=1);editor.columnconfigure(1,weight=1)
        ttk.Button(p,text='保存档案信息',command=self.save_metadata).pack(anchor='w')

    def refresh_archive(self):
        self.records.delete(*self.records.get_children())
        for r in self.archive.events(self.archive_query.get()):
            self.records.insert('','end',iid=r['event_id'],values=('照片' if r['kind']=='photo' else '录音',r['title'],r['created_at'][:19],
                str(r['bird_count'])+' 鸟框' if r['kind']=='photo' else str(r['candidate_count'])+' 候选（非个体）'))

    def select_record(self,event=None):
        selected=self.records.selection()
        self.record_id=selected[0] if len(selected)==1 else None
        if not self.record_id:
            self.put(self.record_text,f'已选 {len(selected)} 条档案，可批量删除。');return
        r=self.archive.detail(self.record_id);result=r['result']
        for key,var in self.meta.items():var.set(r[key])
        lines=['类型：'+r['kind'],'原文件：'+r['source_path']]
        for b in result.get('boxes',[]):
            info=b['species_info'];sci=info.get('scientific_name') or info.get('name','')
            lines.append(f"{b['bird_id']} | {label(self.catalog.by_name.get(sci,info))} | 检测 {b.get('confidence',0):.1%} | 分类 {info.get('confidence',0):.1%} | 框 {b['xyxy']}")
        for c in result.get('candidates',[]):lines.append(f"{label(c)} | {c['confidence']:.1%} | {c['evidence_seconds']:.2f}–{c['evidence_end_seconds']:.2f}s | 待人工确认")
        lines.append('双击此档案查看原图或录音证据。')
        self.put(self.record_text,'\n\n'.join(lines))

    def open_record(self,event=None):
        if not self.record_id:return
        r=self.archive.detail(self.record_id);result=r['result']
        if r['kind']=='audio':self.show_audio(result,self.catalog.resolve(r['source_path']));return
        try:
            from PIL import Image
            from .species_names import annotate_species
            reference=result.get('snapshot') or r['source_path']
            with Image.open(self.catalog.resolve(reference)) as im:image=annotate_species(im,result.get('boxes',[]),self.app.name_catalog)
            self.app._open_zoom_modal(image,r['title'])
        except Exception as error:self.error(error)

    def save_metadata(self):
        if not self.record_id:return
        try:self.archive.update(self.record_id,**{key:var.get() for key,var in self.meta.items()});self.refresh_archive()
        except Exception as error:self.error(error)

    def delete(self):
        ids=list(self.records.selection())
        if ids:self.archive.delete(ids);self.refresh_archive();self.record_id=None;self.put(self.record_text,'已从档案列表删除；原始文件保留，可撤销。')

    def undo(self):self.archive.undo();self.refresh_archive()

    def backup(self):
        path=filedialog.asksaveasfilename(parent=self.window,defaultextension='.sqlite3',initialfile='bird_library_backup.sqlite3')
        if path:
            try:self.archive.backup(path);messagebox.showinfo('备份完成','数据库备份已保存。移动到其他电脑时，还需一起复制 data/media、outputs 和 assets/guide。',parent=self.window)
            except Exception as error:self.error(error)

    def import_history(self):
        if self.future and not self.future.done():return
        self.reset_preview();self.preview_status.set('正在后台导入输出目录中的历史结果…')
        self.archive_feedback.set('正在后台导入历史结果，请稍候…')
        def task():
            good=bad=0
            with Archive(self.root) as archive:
                for path in self.app.output_root.rglob('result.json'):
                    try:archive.ingest(json.loads(path.read_text(encoding='utf-8-sig')));good+=1
                    except Exception:bad+=1
            return {'imported':good,'failed':bad}
        self.future=self.pool.submit(task);self.future_generation=self.generation

    def build_audio(self):
        p=self.pages['audio']
        ttk.Label(p,text='导入录音后逐段查找鸟声；选择候选，可听取它对应的声音片段。所有分析均在本机完成。',wraplength=1000).pack(anchor='w')
        row=ttk.Frame(p);row.pack(fill='x',pady=8)
        ttk.Button(row,text='添加录音到首页队列',command=self.add_audio).pack(side='left')
        ttk.Button(row,text='整段概览（最多12秒）',command=self.overview).pack(side='left',padx=6)
        self.audio_info=tk.StringVar(value='尚未选择录音。')
        ttk.Label(p,textvariable=self.audio_info,wraplength=1000).pack(anchor='w',pady=8)
        self.candidates=ttk.Treeview(p,columns=('name','score','time','status'),show='headings',height=5)
        for key,title,width in [('name','鸟种候选（学名）',420),('score','模型分数',100),('time','证据时间',140),('status','状态',150)]:
            self.candidates.heading(key,text=title);self.candidates.column(key,width=width)
        self.candidates.pack(fill='x');self.candidates.bind('<<TreeviewSelect>>',self.select_candidate)
        self.audio_host=ttk.Frame(p,height=self.app._px(205));self.audio_host.pack(fill='x',pady=self.app._px(8));self.audio_host.pack_propagate(False)
        self.audio_text=self.text(p)
        self.put(self.audio_text,'使用方法\n\n1. 添加录音到首页队列，点击「开始识别」。\n2. 完成后，这里显示鸟种候选及出现时间。\n3. 选择候选，对照声谱图并播放对应片段。\n\n支持 WAV、MP3、FLAC、OGG、Opus 和 AIFF。声音候选需结合现场情况核验。')
        ttk.Label(p,text='候选数量不等于鸟的数量；声音候选不自动覆盖照片鸟种。分数不是识别正确率。',wraplength=1000).pack(anchor='w',pady=8)

    def add_audio(self):
        paths=filedialog.askopenfilenames(parent=self.window,title='选择录音（可多选）',filetypes=[('录音','*.mp3 *.wav *.flac *.ogg *.opus *.aif *.aiff')])
        self.app.add_paths(paths)

    def show_audio(self,result,path=None):
        self.show('audio');self.reset_preview();self.audio_result=result;self.audio_path=Path(path or result['source'])
        self.audio_info.set(f"{self.audio_path.name} · {result['duration_seconds']:.2f} 秒 · {result['windows']} 窗口 · 分析 {result.get('total_seconds',0):.2f} 秒")
        self.candidates.delete(*self.candidates.get_children())
        for i,c in enumerate(result.get('candidates',[])):
            self.candidates.insert('','end',iid=str(i),values=(label(c),f"{c['confidence']:.1%}",f"{c['evidence_seconds']:.2f}–{c['evidence_end_seconds']:.2f}s",'较强候选 · 待核验' if c['status']=='strong_candidate' else '弱候选 · 待核验'))
        top=result.get('top_overall')
        self.put(self.audio_text,(result.get('policy_note') or '')+'\n\n'+(result.get('mapping_note') or '')+
                 '\n\n全局最强声音类别：'+(f"{top['scientific_name']} / {top['confidence']:.1%}" if top else '无')+
                 ('\n\n未达到候选门槛，无法确认鸟种。' if not result.get('candidates') else '\n\n选择候选查看它自己的3秒证据；未将不同时间的分数混在一起。'))
        if result.get('candidates'):self.candidates.selection_set('0')
        else:self.overview()

    def select_candidate(self,event=None):
        selected=self.candidates.selection()
        if not selected or not self.audio_result:return
        c=self.audio_result['candidates'][int(selected[0])]
        self.preview(self.audio_path,'evidence',c['evidence_seconds'],label(c)+' · 原始证据窗')

    def overview(self):
        if self.audio_path:self.preview(self.audio_path,'overview',0,'录音开头概览')

    def reset_preview(self):
        self.generation+=1;self.play_when_ready=False
        if self.future:self.future.cancel()
        self.future=None;self.stop();self.play_path=None;self.spectrum_source=None
        if hasattr(self,'play_button'):
            self.play_button.configure(state='disabled',text='▶ 播放叫声');self.spectrogram.configure(image='');self.spectrum_photo=None
            self.play_time.set('');self.play_progress.configure(value=0)

    def preview(self,path,view,start,credit):
        self.reset_preview();self.preview_status.set(credit+'\n正在后台解码和计算声谱图…')
        self.preview_credit=credit;self.future_generation=self.generation
        self.future=self.pool.submit(prepare_preview,self.root,path,view,start)

    def poll(self):
        if self.closed:return
        self.guide.poll()
        if self.future and self.future.done():
            future,self.future=self.future,None
            if self.future_generation==self.generation:
                try:
                    data=future.result()
                    if 'imported' in data:
                        self.refresh_archive();self.preview_status.set(f"历史导入 {data['imported']} 条，失败 {data['failed']} 条；重复内容不会新增档案。")
                        self.archive_feedback.set(self.preview_status.get())
                    else:
                        self.spectrum_source=data['image'];self.render_spectrum()
                        self.play_path=data['wav'];self.play_button.configure(state='normal')
                        self.clip_duration=data['end']-data['start'];self.play_progress.configure(maximum=self.clip_duration,value=0)
                        self.play_time.set(f"0.0 / {self.clip_duration:.1f}s")
                        self.preview_status.set(f"{self.preview_credit}\n时间 {data['start']:.2f}–{data['end']:.2f}s · 纵轴 0–{data['max_khz']:.1f} kHz（向上递增）")
                        if self.play_when_ready:self.play()
                except Exception as error:self.preview_status.set('读取失败：'+str(error))
        if self.started_playing is not None:
            import time
            elapsed=min(self.clip_duration,time.monotonic()-self.started_playing)
            self.play_progress.configure(value=elapsed);self.play_time.set(f"{elapsed:.1f} / {self.clip_duration:.1f}s")
            if elapsed>=self.clip_duration:self.started_playing=None;self.play_button.configure(text='▶ 再听一次')
        self.timer=self.window.after(80,self.poll)

    def tab_changed(self,event=None):
        if not hasattr(self,'preview_frame'):return
        self.reset_preview();self.position_preview()
        selected=self.tabs.select()
        if selected==str(self.pages['guide']):
            if self.guide.selected:self.guide.reference_audio()
        elif selected==str(self.pages['audio']):
            if self.audio_result and self.candidates.selection():self.select_candidate()
            else:self.preview_status.set('选择一条录音或候选，查看对应声音证据。')

    def play(self):
        if self.play_path:
            try:
                import time
                self.player.play(self.play_path);self.started_playing=time.monotonic();self.play_button.configure(text='▶ 重新播放')
            except Exception as error:self.error(error)

    def stop(self):
        self.started_playing=None
        try:self.player.stop()
        except RuntimeError:pass

    def error(self,error):messagebox.showerror('本地资料',str(error),parent=self.window)


    def position_preview(self):
        selected=self.tabs.select()
        if selected==str(self.pages['guide']):host=self.guide.audio_host
        elif selected==str(self.pages['audio']):host=self.audio_host
        else:self.preview_frame.place_forget();return
        self.preview_frame.place(in_=host,x=0,y=0,relwidth=1,relheight=1);self.preview_frame.lift()
        self.render_spectrum()

    def render_spectrum(self):
        if self.spectrum_source is None or not hasattr(self,'spectrogram'):return
        from PIL import ImageTk
        P=self.app._px
        width=max(P(220),self.preview_frame.winfo_width()-P(12))
        self.preview_label.configure(wraplength=width)
        height=max(P(50),self.preview_frame.winfo_height()-self.preview_label.winfo_reqheight()-P(55))
        self.spectrum_photo=ImageTk.PhotoImage(self.spectrum_source.resize((width,height)),master=self.window)
        self.spectrogram.configure(image=self.spectrum_photo)

    def return_home(self):
        self.stop();self.window.withdraw();self.app.window.lift()

    def close(self):
        if self.closed:return
        self.closed=True;self.reset_preview();self.window.after_cancel(self.timer)
        self.guide.close();self.pool.shutdown(wait=False,cancel_futures=True);self.archive.close();self.window.destroy()
